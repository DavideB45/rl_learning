import os
import sys
sys.path.insert(1, os.path.join(sys.path[0], '../'))
from global_var import *
if 'MUJOCO_GL' not in os.environ and sys.platform != 'darwin': # no EGL on macOS, MuJoCo picks its default there
	os.environ['MUJOCO_GL'] = 'egl'
	os.environ['MUJOCO_EGL_DEVICE_ID'] = GPU_ID
	os.environ['CUDA_VISIBLE_DEVICES'] = GPU_ID

# Every module shares this dict (from global_var import *): from here on data, checkpoints and physics are those of
# the target sim. Note that this also changes GRASP, which CURRENT_ENV points to, for this process.
CURRENT_ENV.update(GRASP_S2S)

import time
from stable_baselines3.ppo import PPO

from helpers.data import make_seq_dataloader_safe, get_data_path
from helpers.model_loader import load_vq_vae, load_lstm_quantized, save_vq_vae, save_lstm_quantized
from helpers.general import best_device
from envs.simulator import MetaDreamEnv
from envs.wrapper import evaluate_gathering
from learning_loop import tune_vq, tune_lstm, SMOOTHING, colors, reset

'''
Sim-to-sim fine-tuning: start from the VQ-VAE, LSTM and PPO trained in the source sim (GRASP, S2S_SOURCE_MODELS)
and keep training them on few episodes of a target sim with other physics (GRASP_S2S['physics']).
1 - evaluate the source models in the target sim (S2S_EVAL_EP episodes, these become the validation set)
2 - gather S2S_INIT_EP episodes with the source policy (training set)
3 - each round: 1 epoch of VQ-VAE, 1 epoch of LSTM, one short PPO update in the dream, gather S2S_ROUND_EP episodes;
    every S2S_EVAL_EVERY rounds evaluate again (S2S_EVAL_EP more validation episodes)
Writes every target episode to <LOG_NAME>_s2s.csv: round, phase (eval/gather), target episodes used so far
(the interaction budget, the x axis that counts on the real robot), return, success.
'''

EP_STEPS = SEQ_LEN # steps of a GraspEnv episode
LOG = LOG_NAME + '_s2s.csv'
DEVICE = best_device()

def load_source():
	'''Load the source checkpoints and save copies in the target models dir: the fine-tuning updates the copies'''
	source = {**CURRENT_ENV, 'models': S2S_SOURCE_MODELS}
	vq = load_vq_vae(source, CODEBOOK_SIZE, CODE_DEPTH, LATENT_DIM, True, SMOOTHING, DEVICE)
	lstm = load_lstm_quantized(source, vq, DEVICE, HIDDEN_DIM, SMOOTHING, cl=False, kl=False)
	agent = PPO.load(S2S_SOURCE_MODELS + S2S_SOURCE_AGENT)
	os.makedirs(CURRENT_ENV['models'], exist_ok=True)
	save_vq_vae(CURRENT_ENV, vq, smooth=SMOOTHING)
	save_lstm_quantized(CURRENT_ENV, lstm, tf=SMOOTHING)
	agent.save(CURRENT_ENV['models'] + 'agent' + f'{EXP_ID}')
	return vq, lstm, agent

def tune_agent(env:MetaDreamEnv) -> PPO:
	'''
	Continue training the agent in the dream with a short rollout (S2S_PPO_N_STEPS per env instead of the 500 of
	learning_loop.py), so that S2S_PPO_STEPS can be a single small update instead of at least 50*500 steps
	'''
	agent = PPO.load(CURRENT_ENV['models'] + 'agent' + f'{EXP_ID}', env, custom_objects={'n_steps': S2S_PPO_N_STEPS})
	agent = agent.learn(S2S_PPO_STEPS, progress_bar=False, reset_num_timesteps=False)
	agent.save(CURRENT_ENV['models'] + 'agent' + f'{EXP_ID}')
	return agent

def log(round:int, phase:str, n_ep:int, rew:list[float], succ:list[bool]):
	with open(LOG, 'a') as f:
		for r, s in zip(rew, succ):
			f.write(f'{round},{phase},{n_ep},{r:.3f},{int(s)}\n')
	color = colors[2] if phase == 'eval' else colors[-1]
	print(f"{color}Round {round} {phase}: {len(rew)} episodes, mean reward {sum(rew)/len(rew):.2f}, "
		f"success {sum(succ)/len(succ):.2%} | target episodes used: {n_ep}{reset}")

def gather(vq, lstm, agent, n_episodes:int, training_set:bool) -> tuple[list[float], list[bool]]:
	return evaluate_gathering(vq, lstm, agent, n_sample=n_episodes*EP_STEPS, training_set=training_set, round=EXP_ID)

def main():
	for training_set in (True, False):
		path = get_data_path(CURRENT_ENV['img_dir'], training_set, EXP_ID)
		if os.path.exists(path):
			raise SystemExit(f"{path} already exists: change EXP_ID or delete it, the target data of a run must start empty")
	print(f"Target physics: {CURRENT_ENV['physics']}")
	start_time = time.time()
	vq, lstm, agent = load_source()
	with open(LOG, 'w') as f:
		f.write('round,phase,target_episodes,rew,success\n')

	# where we start from: the source models, untouched, in the target sim
	rew, succ = gather(vq, lstm, agent, S2S_EVAL_EP, training_set=False)
	n_ep = len(rew)
	log(0, 'eval', n_ep, rew, succ)
	rew, succ = gather(vq, lstm, agent, S2S_INIT_EP, training_set=True)
	n_ep += len(rew)
	log(0, 'gather', n_ep, rew, succ)

	for round in range(1, S2S_ROUNDS + 1):
		print(f'Fine-tuning round: {round} of {S2S_ROUNDS}')
		vq = tune_vq(model=vq, num_epocs=S2S_VQ_EPOCS, lr=S2S_VQ_LR, reg=SMOOTH, wd=VQ_WD)
		tr_seq = make_seq_dataloader_safe(get_data_path(CURRENT_ENV['img_dir'], True, EXP_ID), vq, SEQ_LEN, 128, max_ep=SEQ_EP_TR)
		vl_seq = make_seq_dataloader_safe(get_data_path(CURRENT_ENV['img_dir'], False, EXP_ID), vq, SEQ_LEN, 128, max_ep=SEQ_EP_VL)
		lstm = tune_lstm(lstm, tr=tr_seq, vl=vl_seq, encoder=vq, num_epocs=S2S_LSTM_EPOCS, lr=LSTM_LR, wd=LSTM_WD)

		dream_env = MetaDreamEnv(vq, lstm, vl_seq, init_len=INIT_LEN, ep_len=DREAM_LEN, num_envs=50)
		agent = tune_agent(dream_env)

		rew, succ = gather(vq, lstm, agent, S2S_ROUND_EP, training_set=True)
		n_ep += len(rew)
		log(round, 'gather', n_ep, rew, succ)
		if round % S2S_EVAL_EVERY == 0:
			rew, succ = gather(vq, lstm, agent, S2S_EVAL_EP, training_set=False)
			n_ep += len(rew)
			log(round, 'eval', n_ep, rew, succ)
		print(f"\033[1;31m--- {time.strftime('%H:%M:%S', time.gmtime(time.time()-start_time))} ---\033[0m")

if __name__ == '__main__':
	main()

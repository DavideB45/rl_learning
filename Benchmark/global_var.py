import numpy as np
EXP_ID = 6
LOG_NAME = f'res_{EXP_ID}'
GPU_ID = f"{EXP_ID%4}" # window 2 - peg 3

IMG_DIR = "imgs/"
TRANSITIONS = "action_reward_data.json"
MODELS_DIR = "models/"

# ELEANOR trunk grasp task (MuJoCo), from the eleanor-sim repo (../../eleanor-sim, `gym_tasks.grasp_env.GraspEnv`)
# 15-step episodes, action = change of the 7 tendon actuations, proprioception = the 7 actuations
GRASP_DATA_DIR = "data/grasp/"
GRASP = {
	"env_name": "EleanorGrasp-v0",
	"img_dir": GRASP_DATA_DIR + IMG_DIR,
	"models": GRASP_DATA_DIR + MODELS_DIR + f"{EXP_ID}/",
	"a_size": 7,
	"render_size": 64,
	"camera": "close", # a view of eleanor_sim/configs/cameras.yaml: front, close, side, three_quarter
	"yaw_range": (-30.0, 30.0), # start pose turn [deg], the default training setup of the eleanor-sim notes
	"randomize_defects": False,
	"physics": None, # factors on the fields of eleanor-sim's steady_speed.yaml, None = the yaml as it is (see GRASP_S2S)
}

# Sim-to-sim (policy/sim2sim_loop.py): fine-tune models trained on GRASP in a target sim with other physics.
# The target has its own data and models (data/grasp-s2s/), the source checkpoints are copied, never overwritten.
GRASP_S2S = {
	**GRASP,
	"img_dir": "data/grasp-s2s/" + IMG_DIR,
	"models": "data/grasp-s2s/" + MODELS_DIR + f"{EXP_ID}/",
	# "<section>.<field>" of steady_speed.yaml -> factor. Stiffer and more damped: the trunk is slower and harder to bend
	"physics": {"rod.youngs_modulus": 1.2, "dynamics.damping_settle": 1.2},
}

CURRENT_ENV = GRASP

LATENT_DIM = 4
CODE_DEPTH = 16
CODEBOOK_SIZE = 32
SMOOTH = 5
VQ_EPOCS = 20 # used in learning loop for the initial training, then 1 epoch for each round
VQ_LR = 1e-3
VQ_WD = 0.001

EP_ON_LOOP = 20 # the VQ-VAE trains on at most EP_ON_LOOP*500 images per round

# an episode of the grasp task gives exactly one SEQ_LEN window, so the LSTM datasets are sized in episodes
SEQ_EP_TR = 500 # episodes sampled for the LSTM training set each round
SEQ_EP_VL = 100 # episodes for the LSTM validation set (also the start states of the dream env)

SEQ_LEN = 15 # = GraspEnv.T, a whole episode
INIT_LEN = 1
REW_WEIGHT = 1
USE_KL = True

HIDDEN_DIM = 1024
LSTM_EPOCS = 2 # used in learning loop for the initial training, then 1 epoch for each round
LSTM_LR = 5e-5
LSTM_WD = 1e-3
PROP_SIZE = 7 # the tendon actuations; the object position of the GraspEnv observation is privileged and unused


N_ROUNDS = 1000 # starts with INIT_GATHER interacitons, then add 500 each round, N_rounds=(total_interactions-INIT_GATHER*2)/1000
PPO_STEPS = 20000
DREAM_LEN = SEQ_LEN - INIT_LEN
PPO_LR = 0.0003
INIT_GATHER = 5000

# Sim-to-sim fine-tuning (policy/sim2sim_loop.py); episode counts are target-env episodes (15 steps each)
S2S_SOURCE_MODELS = GRASP_DATA_DIR + MODELS_DIR + "12/" # checkpoints trained in the source sim (GRASP)
S2S_SOURCE_AGENT = "agent12" # file name of the PPO agent there, without .zip (e.g. "agent_best12")
S2S_EVAL_EP = 20 # evaluation episodes: before any fine-tuning, then every S2S_EVAL_EVERY rounds (validation set)
S2S_EVAL_EVERY = 10
S2S_INIT_EP = 10 # episodes gathered with the source policy before the first round (training set)
S2S_ROUND_EP = 5 # episodes gathered each round
S2S_ROUNDS = 100
S2S_VQ_EPOCS = 1 # per round
S2S_LSTM_EPOCS = 1 # per round
S2S_VQ_LR = VQ_LR / np.log(N_ROUNDS*5 + 4) # where the decay of learning_loop.py ended, i.e. the source's last lr
S2S_PPO_N_STEPS = 100 # rollout per dream env (50 envs -> 5000 steps per update), learning_loop.py uses 500
S2S_PPO_STEPS = 5000 # per round: one PPO update

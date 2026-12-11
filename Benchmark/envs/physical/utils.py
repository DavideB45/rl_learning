"""
Real-to-sim image translation for the physical ELEANOR trunk.

The policy and world model are trained on MuJoCo renders of the trunk (envs/wrapper.py, camera "close"):
a flat orange tube, lit from the top left, on an almost black background. Rather than adapting the models to
real images, the real camera frame is made to look like a render: the trunk is segmented by its orange colour
(nothing else in the final setup is orange) and redrawn as the sim draws it.

	sim_img = real_to_sim(frame)               # frame: HxWx3 RGB uint8 (numpy or PIL), -> 64x64x3 uint8

Run this file to convert the test photos and videos in tmp/real_to_sim/{img,vids}/ (gitignored) and save
side by side comparisons next to them.
"""
import numpy as np
import cv2
from PIL import Image, ImageOps

# Colours of the eleanor-sim renderer (eleanor_sim/configs/cameras.yaml), as measured on a 64x64 render
SIM_BACKGROUND = (15, 18, 22)
SIM_TRUNK = (255, 145, 27) # lit side of the trunk
SIM_SHADOW = 0.55 # brightness of the trunk's unlit (right) edge relative to SIM_TRUNK

# Orange in OpenCV HSV (H in [0, 180)). Red tape / wires (H < ~6) and the pale white tubes are excluded
ORANGE_LO = (7, 110, 80)
ORANGE_HI = (26, 255, 255)


def _to_rgb_array(img) -> np.ndarray:
	if isinstance(img, Image.Image):
		img = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
	img = np.asarray(img)
	assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8, "expected an HxWx3 uint8 RGB image"
	return img


def center_square(shape) -> tuple:
	'''
	The largest centred square of an image of shape (h, w, ...), as an (x0, y0, x1, y1) crop box.
	'''
	h, w = shape[:2]
	s = min(h, w)
	x0, y0 = (w - s) // 2, (h - s) // 2
	return (x0, y0, x0 + s, y0 + s)


def crop_box(img:np.ndarray, box:tuple) -> np.ndarray:
	'''
	img[y0:y1, x0:x1] for box = (x0, y0, x1, y1); the parts of the box outside the image are black.
	'''
	x0, y0, x1, y1 = box
	h, w = img.shape[:2]
	out = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
	sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
	if sx1 > sx0 and sy1 > sy0:
		out[sy0-y0:sy1-y0, sx0-x0:sx1-x0] = img[sy0:sy1, sx0:sx1]
	return out


def segment_orange(img, work_size:int=256, close_frac:float=0.04, open_frac:float=0.015,
		min_area_frac:float=0.05) -> np.ndarray:
	'''
	Binary silhouette (HxW bool, at work resolution) of the orange trunk in an RGB image.

	The trunk is a translucent lattice wrapped by white tubes, so the raw colour mask is full of holes:
	it is closed and hole-filled into a solid silhouette, then opened to drop thin orange things (wires),
	and only the connected components with at least min_area_frac of the largest one's area are kept.
	img: HxWx3 RGB uint8, already cropped; work_size: resolution of the longest side during segmentation;
	close_frac / open_frac: kernel sizes as fractions of work_size.
	'''
	img = _to_rgb_array(img)
	h, w = img.shape[:2]
	scale = work_size / max(h, w)
	small = cv2.resize(img, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
	hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
	mask = cv2.inRange(hsv, ORANGE_LO, ORANGE_HI)

	def ellipse(frac):
		k = max(1, int(round(frac*work_size))) | 1
		return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

	mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(close_frac))
	mask = _fill_holes(mask)
	mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ellipse(open_frac))

	n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
	if n <= 1:
		return np.zeros(mask.shape, bool)
	areas = stats[1:, cv2.CC_STAT_AREA]
	keep = 1 + np.flatnonzero(areas >= min_area_frac*areas.max())
	return np.isin(labels, keep)


def _fill_holes(mask:np.ndarray) -> np.ndarray:
	# flood the background from a padded border: whatever is not reached is a hole
	padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
	flood = padded.copy()
	cv2.floodFill(flood, np.zeros((padded.shape[0]+2, padded.shape[1]+2), np.uint8), (0, 0), 255)
	return (padded | cv2.bitwise_not(flood))[1:-1, 1:-1]


def render_sim_style(mask:np.ndarray, out_size:int=64, shade:bool=True) -> np.ndarray:
	'''
	Draws a silhouette the way the sim renders the trunk: SIM_TRUNK on SIM_BACKGROUND, at out_size x out_size
	(area-averaged from the mask resolution, so the edges are anti-aliased).
	shade: darken each row of the silhouette from left (lit) to right (SIM_SHADOW), like the sim's light from
	the top left on a tube. It is row-wise, so a strongly curled trunk is shaded only approximately.
	'''
	h, w = mask.shape
	bright = np.zeros((h, w), np.float32)
	if shade:
		for y in np.flatnonzero(mask.any(1)):
			xs = np.flatnonzero(mask[y])
			x0, x1 = xs[0], xs[-1]
			u = (xs - x0) / max(x1 - x0, 1) # 0 = left edge, 1 = right edge
			bright[y, xs] = 1.0 - (1.0 - SIM_SHADOW) * u**2
	else:
		bright[mask] = 1.0

	m = mask.astype(np.float32)
	trunk = np.asarray(SIM_TRUNK, np.float32)
	bg = np.asarray(SIM_BACKGROUND, np.float32)
	full = m[..., None] * bright[..., None] * trunk + (1.0 - m[..., None]) * bg
	out = cv2.resize(full, (out_size, out_size), interpolation=cv2.INTER_AREA)
	return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def real_to_sim(img, crop:tuple=None, out_size:int=64, shade:bool=True, return_mask:bool=False):
	'''
	Turns a real camera frame of the trunk into a sim-looking out_size x out_size RGB uint8 image.

	img: HxWx3 RGB uint8 numpy array or PIL image (frames from OpenCV are BGR: convert them first);
	crop: (x0, y0, x1, y1) box in img pixels that matches the field of view of the sim camera; it should be
	square (it is resized to a square) and may extend past the frame (that part is black).
	Default: the centred square of the frame. The crop has to be calibrated once against the sim view for the real camera placement;
	return_mask: also return the boolean silhouette (at segmentation resolution).
	'''
	img = _to_rgb_array(img)
	x0, y0, x1, y1 = crop if crop is not None else center_square(img.shape)
	img = crop_box(img, (x0, y0, x1, y1))
	mask = segment_orange(img)
	out = render_sim_style(mask, out_size=out_size, shade=shade)
	return (out, mask) if return_mask else out


def full_square(shape) -> tuple:
	'''
	The centred square box that contains the whole image of shape (h, w, ...) (it extends past the short side).
	'''
	h, w = shape[:2]
	s = max(h, w)
	x0, y0 = (w - s) // 2, (h - s) // 2
	return (x0, y0, x0 + s, y0 + s)


def preview_tile(real:np.ndarray, crop:tuple=None, tile:int=256, **kwargs) -> np.ndarray:
	'''
	real | detected trunk (cyan overlay) | sim-style output (nearest-neighbour upscaled), side by side,
	as a tile x 3*tile RGB uint8 image. real: HxWx3 RGB uint8; crop: as in real_to_sim (default: full_square).
	'''
	real = _to_rgb_array(real)
	box = crop if crop is not None else full_square(real.shape)
	sim, mask = real_to_sim(real, crop=box, return_mask=True, **kwargs)
	view = cv2.resize(crop_box(real, box), (tile, tile), interpolation=cv2.INTER_AREA)
	overlay = view.copy()
	m = cv2.resize(mask.astype(np.uint8), (tile, tile), interpolation=cv2.INTER_NEAREST).astype(bool)
	overlay[m] = (0.5*overlay[m] + 0.5*np.array([0, 255, 255])).astype(np.uint8)
	big = cv2.resize(sim, (tile, tile), interpolation=cv2.INTER_NEAREST)
	return np.concatenate([view, overlay, big], 1)


def real_to_sim_video(in_path:str, out_path:str, crop:tuple=None, tile:int=384, sim_path:str=None,
		**kwargs) -> int:
	'''
	Converts every frame of a video and writes a side by side preview video (see preview_tile) to out_path
	(.mp4), at the input frame rate. sim_path: optionally also write the bare out_size sim-style frames there
	(.mp4, upscaled x4 nearest-neighbour so players show them). kwargs go to real_to_sim. Returns the frame count.
	'''
	cap = cv2.VideoCapture(in_path)
	if not cap.isOpened():
		raise IOError(f"cannot open {in_path}")
	fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
	writers = {}

	def write(path, frame_rgb):
		if path not in writers:
			h, w = frame_rgb.shape[:2]
			for codec in ("avc1", "mp4v"): # H.264 when available (plays in QuickTime), else MPEG-4
				wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
				if wr.isOpened():
					break
			writers[path] = wr
		writers[path].write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

	n = 0
	while True:
		ok, frame = cap.read()
		if not ok:
			break
		rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
		box = crop if crop is not None else full_square(rgb.shape)
		write(out_path, preview_tile(rgb, crop=box, tile=tile, **kwargs))
		if sim_path is not None:
			sim = real_to_sim(rgb, crop=box, **kwargs)
			write(sim_path, cv2.resize(sim, (4*sim.shape[1], 4*sim.shape[0]), interpolation=cv2.INTER_NEAREST))
		n += 1
	cap.release()
	for wr in writers.values():
		wr.release()
	return n


if __name__ == "__main__":
	# python envs/physical/utils.py [out_dir]: previews of the photos in tmp/real_to_sim/img/ and the videos in
	# tmp/real_to_sim/vids/ (gitignored), written next to them unless out_dir is given
	import os
	import sys
	sys.path.insert(1, os.path.join(sys.path[0], '../../'))

	data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tmp', 'real_to_sim')
	img_dir, vid_dir = os.path.join(data_dir, 'img'), os.path.join(data_dir, 'vids')
	img_out = sys.argv[1] if len(sys.argv) > 1 else img_dir
	vid_out = sys.argv[1] if len(sys.argv) > 1 else vid_dir
	os.makedirs(img_out, exist_ok=True)
	os.makedirs(vid_out, exist_ok=True)

	names = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))
			and not f.startswith('real_to_sim'))
	if names:
		rows = [preview_tile(Image.open(os.path.join(img_dir, name))) for name in names]
		out_path = os.path.join(img_out, 'real_to_sim_preview.png')
		Image.fromarray(np.concatenate(rows, 0)).save(out_path)
		print(f"{len(names)} photos: real | mask | sim-style  ->  {out_path}")

	if os.path.isdir(vid_dir):
		for name in sorted(f for f in os.listdir(vid_dir) if f.lower().endswith(('.mov', '.mp4', '.avi', '.m4v'))
				and not f.startswith('real_to_sim')):
			stem = os.path.splitext(name)[0]
			out_path = os.path.join(vid_out, f'real_to_sim_{stem}.mp4')
			sim_path = os.path.join(vid_out, f'real_to_sim_{stem}_64.mp4')
			n = real_to_sim_video(os.path.join(vid_dir, name), out_path, sim_path=sim_path)
			print(f"{name}: {n} frames  ->  {out_path}, {sim_path}")

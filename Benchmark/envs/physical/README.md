# Real-to-sim image translation

The policy and world model are trained on MuJoCo renders of the trunk (camera `close`, 64x64). For the
physical robot we don't adapt the models to real images. Instead, each real camera frame is made to look like a
render. Code: `envs/physical/utils.py`.

```python
from envs.physical.utils import real_to_sim
sim_img = real_to_sim(frame_rgb, crop=(x0, y0, x1, y1))   # -> 64x64x3 uint8, sim-style
```

## How it works

1. **Crop**: `crop=(x0, y0, x1, y1)`, a square box in frame pixels that should match the field of view of the
   sim camera. It may extend past the frame edge, where it is padded with black. Default: the centred square.
2. **Segment**: HSV threshold on orange (`ORANGE_LO`/`ORANGE_HI`). This excludes the red tape/wires and the
   white tubes. The trunk is a translucent lattice, so the mask is closed and hole-filled into a solid
   silhouette. It is then opened to drop thin orange things (loose wires), and only the large connected
   components are kept.
3. **Redraw**: the silhouette is painted in the sim colours, measured on a 64x64 render (background
   `(15, 18, 22)`, trunk `(255, 145, 27)`). Each row is shaded darker from left to right to mimic the sim's
   light from the top left. The result is area-downsampled to 64x64, so the edges are anti-aliased like the render.

Helpers: `segment_orange`, `render_sim_style`, `crop_box`, `center_square`, `full_square`, `preview_tile`,
`real_to_sim_video`.

Photos and videos are not in git: they live in `tmp/real_to_sim/img/` and `tmp/real_to_sim/vids/` (gitignored).
Run `python envs/physical/utils.py [out_dir]` to convert every photo and video there. The outputs go to
`out_dir`, or next to the inputs by default:

- `tmp/real_to_sim/img/real_to_sim_preview.png`: the photos, as real | detected trunk (cyan) | sim-style 64x64
- `tmp/real_to_sim/vids/real_to_sim_IMG_1763.mp4`: the same three panels for every frame of `IMG_1763.mov`
- `tmp/real_to_sim/vids/real_to_sim_IMG_1763_64.mp4`: only the 64x64 sim-style frames, upscaled x4 (nearest-neighbour)

## Observations from the test photos and video

- No false positives in the video: skin, the wooden shelf and the posters are not picked up as orange
  (checked on sampled frames).
- The silhouette is good both when the trunk hangs straight and when it is bent.
- Where a hand occludes the trunk, the part beyond the hand can split into a separate blob (around frame 200
  of `IMG_1763`). This should not happen in the real setup, where nothing touches the trunk.
- In the previews the trunk is small in the 64x64 output, because the whole portrait frame is padded to a
  square. A calibrated crop should make it fill the image as in the `close` view.

## Open points before using it on the robot

- **Orange acrylic mount**: the box at the top of the trunk is orange and gets segmented as trunk, while the
  sim draws a thin grey base plate there. Options: cover it, keep it out of the crop, or add an "ignore
  region" option to `real_to_sim`.
- **Crop calibration**: once the camera is mounted, choose `crop` so the view matches the sim `close` camera.
  To check it, put a converted frame next to a sim render of a similar pose.
- **The object**: the sim cylinder is green, and only the trunk is redrawn for now. If the real object is
  green as well, it can be segmented the same way and drawn on top in the sim green.
- **Shading**: the left-to-right darkening is computed per row. It is only approximate for a strongly curled
  trunk, and there is a faint brightness step at the brown collar. At 64x64 this matters much less than the
  silhouette.
- **Colour order**: OpenCV frames are BGR. Convert them to RGB before calling `real_to_sim`
  (`real_to_sim_video` already does).

## `free.mp4`: matching the free-moving robot in the sim

The tutor's video of the robot babbling (no Vicon, actuation or camera data available). Everything was
recovered from the video itself. Videos in `tmp/real_to_sim/vids/`; data and scripts in `tmp/real_to_sim/free_fit/` (all gitignored).

- **Real camera** (`camfit2.py` -> `cam_fit2.json`): fitted on the trunk rings and the frame posts of a rest
  frame. About 3.8 m from the trunk, 0.62 m below the base plate, f = 1595 px at 848x478 (vertical FOV 17 deg,
  a zoomed phone lens), roll 0.4 deg. Which side of the trunk it looks from was chosen by fitting poses on
  11 curled frames for several angles (`alpha_search.py`): the ventral side, like the default views
  (anything from about 150 to 195 deg fits equally well). In sim coordinates: eye ~ (-3.65, 1.16, -0.62),
  i.e. ~1.2 m further back and ~1.2 m to the image-left of `close`.
- **Actuation** (`fit_traj.py` -> `traj_fit.json`, `dl_per_frame.npy`): position-control take-ups of the 7
  motors [m], CEM-fitted every 0.5 s so the sim silhouette matches the segmented real one, then interpolated
  per frame. Silhouette IoU: mean 0.886, 10th percentile 0.84, worst 0.78. The rest pose alone already
  only reaches 0.86, so most of the residual is the model/camera, not the fit. Silhouettes do not constrain
  depth, so the take-ups are one plausible actuation, not the real motor commands.
- **Videos**: `free_sim.mp4` (sim, realistic look, from the real camera), `free_real_vs_sim.mp4`,
  `free_centered.mp4` (the real video re-aimed at the trunk), `free_centered_real_vs_sim.mp4`.
- **Re-centred camera** ("lab" view, close to the default `close`): same eye as the real camera, no roll,
  `eye: [-3.65, 1.16, -0.62]`, `target: [-0.05, -0.13, -0.51]`, `focal: 1539` (448x448). The real video is
  warped to it with the exact rotation homography for that eye, so the two match pixel for pixel in geometry. The trunk
  cannot be fully centred without black borders (only 185 px of image left of it), so it sits at ~40%
  from the left. It needs a per-view `target`: `eleanor_sim.render` supports that, `mujoco_sim` does not yet.
- The scripts need the `realistic` branch of eleanor-sim exported next to them, and are run from that folder:
  `mkdir -p tmp/real_to_sim/free_fit/eleanor-realistic && git -C ../../eleanor-sim archive realistic | tar -x -C tmp/real_to_sim/free_fit/eleanor-realistic`.
- **64x64 check** (`compare64.py` -> `tmp/real_to_sim/vids/free_64_real_vs_sim.{mp4,png}`): in the lab view, the
  real frame through `real_to_sim()` against the plain sim render of the fitted pose (the images the world model
  is trained on). Trunk silhouette IoU at 64x64: mean 0.873, p10 0.84, min 0.75. Visible differences: the black
  straps at cs2 and the tip leave notches in the real silhouette, the real pointed tip cone sticks out past the sim
  tip, the sim draws the grey base plate at the top while `real_to_sim` does not, and the sim shading is smoother.

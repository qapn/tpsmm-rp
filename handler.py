import sys
sys.path.insert(0, '/tpsmm')

import runpod
import traceback

import numpy as np
import yaml
import torch
import imageio.v2 as imageio
from scipy.spatial import ConvexHull
from skimage.transform import resize
from skimage import img_as_ubyte
from tqdm import tqdm

from modules.inpainting_network import InpaintingNetwork
from modules.keypoint_detector import KPDetector
from modules.dense_motion import DenseMotionNetwork
from modules.avd_network import AVDNetwork

IMG_SHAPE = (384, 384)

inpainting = None
kp_detector = None
dense_motion_network = None
avd_network = None
device = None
INIT_ERROR = None


def relative_kp(kp_source, kp_driving, kp_driving_initial):
    source_area = ConvexHull(kp_source['fg_kp'][0].data.cpu().numpy()).volume
    driving_area = ConvexHull(kp_driving_initial['fg_kp'][0].data.cpu().numpy()).volume
    adapt_movement_scale = np.sqrt(source_area) / np.sqrt(driving_area)

    kp_new = {k: v for k, v in kp_driving.items()}
    kp_value_diff = (kp_driving['fg_kp'] - kp_driving_initial['fg_kp'])
    kp_value_diff *= adapt_movement_scale
    kp_new['fg_kp'] = kp_value_diff + kp_source['fg_kp']

    return kp_new


def load_checkpoints(config_path, checkpoint_path, dev):
    with open(config_path) as f:
        config = yaml.full_load(f)

    inp_net = InpaintingNetwork(**config['model_params']['generator_params'],
                                **config['model_params']['common_params'])
    kp_det = KPDetector(**config['model_params']['common_params'])
    dm_net = DenseMotionNetwork(**config['model_params']['common_params'],
                                **config['model_params']['dense_motion_params'])
    avd_net = AVDNetwork(num_tps=config['model_params']['common_params']['num_tps'],
                         **config['model_params']['avd_network_params'])

    inp_net.to(dev)
    kp_det.to(dev)
    dm_net.to(dev)
    avd_net.to(dev)

    checkpoint = torch.load(checkpoint_path, map_location=dev, weights_only=False)

    inp_net.load_state_dict(checkpoint['inpainting_network'])
    kp_det.load_state_dict(checkpoint['kp_detector'])
    dm_net.load_state_dict(checkpoint['dense_motion_network'])
    if 'avd_network' in checkpoint:
        avd_net.load_state_dict(checkpoint['avd_network'])

    inp_net.eval()
    kp_det.eval()
    dm_net.eval()
    avd_net.eval()

    return inp_net, kp_det, dm_net, avd_net


def make_animation(source_image, driving_video, inpainting_network, kp_det,
                   dense_motion_net, avd_net, dev, mode='relative'):
    assert mode in ['standard', 'relative', 'avd']
    with torch.no_grad():
        predictions = []
        source = torch.tensor(source_image[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
        source = source.to(dev)
        driving = torch.tensor(np.array(driving_video)[np.newaxis].astype(np.float32)).permute(0, 4, 1, 2, 3).to(dev)
        kp_source = kp_det(source)
        kp_driving_initial = kp_det(driving[:, :, 0])

        for frame_idx in tqdm(range(driving.shape[2])):
            driving_frame = driving[:, :, frame_idx]
            driving_frame = driving_frame.to(dev)
            kp_driving = kp_det(driving_frame)
            if mode == 'standard':
                kp_norm = kp_driving
            elif mode == 'relative':
                kp_norm = relative_kp(kp_source=kp_source, kp_driving=kp_driving,
                                      kp_driving_initial=kp_driving_initial)
            elif mode == 'avd':
                kp_norm = avd_net(kp_source, kp_driving)
            dense_motion = dense_motion_net(source_image=source, kp_driving=kp_norm,
                                            kp_source=kp_source, bg_param=None,
                                            dropout_flag=False)
            out = inpainting_network(source, dense_motion)
            predictions.append(np.transpose(out['prediction'].data.cpu().numpy(), [0, 2, 3, 1])[0])
    return predictions


def find_best_frame(source, driving, cpu):
    import face_alignment

    def normalize_kp(kp):
        kp = kp - kp.mean(axis=0, keepdims=True)
        area = ConvexHull(kp[:, :2]).volume
        area = np.sqrt(area)
        kp[:, :2] = kp[:, :2] / area
        return kp

    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=True,
                                      device='cpu' if cpu else 'cuda')
    kp_source = fa.get_landmarks(255 * source)
    if kp_source is None:
        return 0
    kp_source = normalize_kp(kp_source[0])
    norm = float('inf')
    frame_num = 0
    for i, image in tqdm(enumerate(driving)):
        try:
            kp_driving = fa.get_landmarks(255 * image)
            if kp_driving is None:
                continue
            kp_driving = normalize_kp(kp_driving[0])
            new_norm = (np.abs(kp_source - kp_driving) ** 2).sum()
            if new_norm < norm:
                norm = new_norm
                frame_num = i
        except Exception:
            pass
    return frame_num


def load_model():
    global inpainting, kp_detector, dense_motion_network, avd_network, device

    print("[init] Loading TPSMM...", flush=True)
    device = torch.device('cuda')

    print("[init] Loading checkpoints...", flush=True)
    inpainting, kp_detector, dense_motion_network, avd_network = load_checkpoints(
        config_path='/tpsmm/config/ted-384.yaml',
        checkpoint_path='/tpsmm/checkpoints/ted.pth.tar',
        dev=device,
    )

    print("[init] TPSMM ready.", flush=True)


try:
    load_model()
except Exception:
    INIT_ERROR = traceback.format_exc()
    print(f"[init] FAILED:\n{INIT_ERROR}", flush=True)


def handler(job):
    if INIT_ERROR:
        return {'error': f'Model failed to load:\n{INIT_ERROR}'}

    import base64
    import io
    import os
    import tempfile

    inp = job['input']

    source_b64 = inp.get('source_image_base64')
    if not source_b64:
        return {'error': 'source_image_base64 is required'}

    driving_b64 = inp.get('driving_video_base64')
    if not driving_b64:
        return {'error': 'driving_video_base64 is required'}

    mode = inp.get('mode', 'relative')
    if mode not in ('standard', 'relative', 'avd'):
        return {'error': f'invalid mode: {mode}'}

    do_find_best_frame = inp.get('find_best_frame', False)

    driving_tmp = None
    out_tmp = None

    try:
        # Decode source image
        raw = base64.b64decode(source_b64)
        source_image = imageio.imread(io.BytesIO(raw))
        source_image = resize(source_image, IMG_SHAPE)[..., :3]

        # Decode driving video to temp file, then read frames
        raw = base64.b64decode(driving_b64)
        tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
        tmp.write(raw)
        tmp.close()
        driving_tmp = tmp.name

        reader = imageio.get_reader(driving_tmp)
        fps = reader.get_meta_data().get('fps', 25)
        driving_video = []
        try:
            for frame in reader:
                driving_video.append(frame)
        except RuntimeError:
            pass
        reader.close()

        if not driving_video:
            return {'error': 'could not read any frames from driving video'}

        driving_video = [resize(frame, IMG_SHAPE)[..., :3] for frame in driving_video]

        # Animate
        if do_find_best_frame:
            i = find_best_frame(source_image, driving_video, cpu=False)
            print(f"Best frame: {i}", flush=True)
            driving_forward = driving_video[i:]
            driving_backward = driving_video[:(i + 1)][::-1]
            predictions_forward = make_animation(source_image, driving_forward,
                                                 inpainting, kp_detector, dense_motion_network,
                                                 avd_network, device, mode=mode)
            predictions_backward = make_animation(source_image, driving_backward,
                                                  inpainting, kp_detector, dense_motion_network,
                                                  avd_network, device, mode=mode)
            predictions = predictions_backward[::-1] + predictions_forward[1:]
        else:
            predictions = make_animation(source_image, driving_video,
                                         inpainting, kp_detector, dense_motion_network,
                                         avd_network, device, mode=mode)

        # Encode output video
        tmp = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
        tmp.close()
        out_tmp = tmp.name
        imageio.mimsave(out_tmp, [img_as_ubyte(frame) for frame in predictions], fps=fps)

        with open(out_tmp, 'rb') as f:
            video_base64 = base64.b64encode(f.read()).decode('utf-8')

        return {
            'video_base64': video_base64,
            'fps': fps,
            'format': 'mp4',
        }
    except Exception as e:
        return {'error': str(e)}
    finally:
        if driving_tmp and os.path.exists(driving_tmp):
            os.unlink(driving_tmp)
        if out_tmp and os.path.exists(out_tmp):
            os.unlink(out_tmp)


runpod.serverless.start({'handler': handler})

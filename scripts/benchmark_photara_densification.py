"""Compare two Photara trainers, stopping at the first drop in held-out PSNR."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


SCENES = {
    "tube": Path("D:/ScanVideo/WeChat_20250712093156"),
    "bieshu1": Path("D:/ScanVideo/bieshu1"),
    "D5XR_06bc92": Path("D:/ScanVideo/D5XR_06bc92/imgs"),
    "london": Path("D:/Models/london"),
    "nyc": Path("D:/Models/nyc"),
}


def digest(file):
    sha = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def dataset(scene):
    folder = SCENES[scene]
    holdouts = 3 if scene == "tube" else 12
    transforms = folder / "transforms.json"
    if scene in ("bieshu1", "D5XR_06bc92"):
        cloud = folder / "sparse_pc.ply"
        frames = json.loads(transforms.read_text(encoding="utf-8-sig"))["frames"]
        images = [folder / frame["file_path"] for frame in frames]
        # Read only the PLY header. Let the trainer detect a sparse initializer
        # next to transforms.json rather than passing it as a dense cloud.
        with cloud.open("rb") as handle:
            header = handle.read(4096).split(b"end_header")[0]
        points = int(re.search(rb"element vertex (\d+)", header)[1])
        files = [transforms, cloud]
        source, image_root = transforms, folder
    else:
        source, image_root = folder / "sparse/0", folder / "images"
        files = [source / name for name in ("cameras.bin", "images.bin", "points3D.bin")]
        with files[2].open("rb") as cloud:
            points = int.from_bytes(cloud.read(8), "little")
        # The local COLMAP sets contain only registered JPEGs.
        images = sorted(f for f in image_root.iterdir() if f.suffix.lower() in (".jpg", ".jpeg"))
    if len(images) < holdouts or not all(f.is_file() for f in images):
        raise ValueError(f"Incomplete input images in {folder}")
    stride = math.ceil(len(images) / holdouts)
    manifest = dict(files={str(f): digest(f) for f in files}, points=points,
                    images=len(images), stride=stride,
                    holdouts={str(i): str(images[i]) for i in range(0, len(images), stride)})
    return source, image_root, manifest


def run(binary, dest, source, images, manifest, *, mode="scene"):
    sha = digest(binary)
    args = [str(binary), "--images", str(images), "--splat-dataset", str(source),
            "--splat", "--mesh=false", "--capture-mode", mode, "--masks", "-",
            "--splat-use-mask=false", "--backend", "cuda", "--splat-strategy", "photara",
            "--splat-iterations", "30000", "--splat-max-resolution", "1280",
            "--splat-eval-split-every", str(manifest["stride"]), "--splat-eval-checkpoints=false",
            "--splat-seed", "42", "--splat-densification-cap", "1000000" if mode == "object" else "3000000",
            "--output", str(dest / "model.ply")]
    info = dict(binary=sha, inputs=manifest, command=args)
    dest.mkdir(parents=True, exist_ok=True)
    log = dest / "training.log"
    record = dest / "run.json"
    if log.exists():
        if json.loads(record.read_text(encoding="utf-8")) != info:
            raise ValueError(f"Inputs or binary changed. Choose a new output folder for {dest}")
    else:
        print(f"Training {dest}", flush=True)
        with log.open("xb") as stream:
            record.write_text(json.dumps(info, indent=2), encoding="utf-8")
            subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=True)
    # Re-validate cached runs too. Never overwrite a partial training log.
    text = log.read_text(encoding="utf-8", errors="replace")
    scores = re.findall(r"splat_render=.*? view=(\d+) psnr=(\S+) ssim=(\S+)", text)
    trace = re.findall(r"splat iteration=(\d+)/30000 view=(\d+).*? image=(\d+x\d+)", text)
    split = (f"splat_eval_split every={manifest['stride']} "
             f"train_views={manifest['images'] - len(scores)} held_out_views={len(scores)}")
    if (digest(binary) != sha or "splat_training_completed iterations=30000 " not in text
            or f"cameras={manifest['images']} initial_points={manifest['points']}" not in text
            or (source.is_file() and f"initial_ply={source.with_name('sparse_pc.ply')}" not in text)
            or "densification_strategy=photara densification_enabled=1" not in text
            or "input=sparse_points" not in text or split not in text
            or f"splat_final_evaluation_views={len(scores)} held_out=1" not in text
            or not all(math.isfinite(float(value)) for _, p, q in scores for value in (p, q))
            or [v for v, _, _ in scores] != list(manifest["holdouts"])
            or [int(i) for i, _, _ in trace] != [1, *range(100, 30001, 100)]
            or any(v in manifest["holdouts"] for _, v, _ in trace)):
        raise ValueError(f"Initialization, training or holdout validation failed in {log}")
    n, seconds = re.search(r"splat_model=.* gaussians=(\d+) training_s=([0-9.]+)", text).groups()
    result = dict(run=info, scores=scores, gaussians=int(n), seconds=float(seconds),
                  psnr=sum(float(p) for _, p, _ in scores) / len(scores),
                  ssim=sum(float(q) for _, _, q in scores) / len(scores),
                  trace=hashlib.sha256(json.dumps(trace).encode()).hexdigest())
    (dest / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("scenes", choices=SCENES, nargs="+")
    args = parser.parse_args()
    for scene in args.scenes:
        mode = "object" if scene == "tube" else "scene"
        inputs = dataset(scene)
        folder = args.output.resolve() / scene
        old = run(args.baseline.resolve(), folder / "baseline", *inputs, mode=mode)
        print(f"{scene} baseline PSNR {old['psnr']:.5f} SSIM {old['ssim']:.6f}", flush=True)
        if args.candidate is None:
            continue
        dest = folder / digest(args.candidate)[:16]
        new = run(args.candidate.resolve(), dest, *inputs, mode=mode)
        if old["trace"] != new["trace"]:
            raise ValueError(f"Training camera trace differs for {scene}")
        delta = new["psnr"] - old["psnr"]
        print(f"{scene} PSNR {new['psnr']:.5f} ({delta:+.5f}) SSIM {new['ssim']:.6f} "
              f"({new['ssim'] - old['ssim']:+.6f}) time {old['seconds']} -> {new['seconds']} s",
              flush=True)
        if delta < 0:
            print(f"Stopping after regression on {scene}.")
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

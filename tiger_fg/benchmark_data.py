"""Download and prepare the published ECom-RF-IMMR evaluation datasets."""
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

DATASET_NAME = "ECom-RF-IMMR"
DEFAULT_REVISION = "cdffdfb99d78d5629a596c0ec5fb7f0f041908a0"
LOOKBENCH_SUBSETS = ("aigen_streetlook", "aigen_studio", "real_streetlook", "real_studio_flat")
BENCHMARKS = {
    "normal": ("1_ECom_RF_IMMR_Normal", ("dataset.jsonl",)),
    "mosaic": ("2_ECom_RF_IMMR_Mosaic", ("dataset.jsonl",)),
    "esspr": ("3_eSSPR", ("esspr.jsonl",)),
    "lookbench": ("4_LookBench", tuple(f"{name}.jsonl" for name in LOOKBENCH_SUBSETS)
                  + ("look_bench_noise.jsonl",)),
}


def selected_benchmarks(names):
    if not names:
        raise ValueError("Select at least one benchmark")
    if "all" in names:
        return list(BENCHMARKS)
    unknown = set(names) - set(BENCHMARKS)
    if unknown:
        raise ValueError(f"Unknown benchmark names: {sorted(unknown)}")
    return list(dict.fromkeys(names))


def download_patterns(names, annotations_only=False):
    patterns = []
    for name in selected_benchmarks(names):
        folder, annotations = BENCHMARKS[name]
        patterns.extend(f"{folder}/{filename}" for filename in annotations)
        if not annotations_only:
            patterns.append(f"{folder}/img_shards/*.tar")
    return patterns


def extract_shard(path, root, folder):
    """Restore dataset-root-relative image files; accept only files and directories."""
    root = Path(root).resolve()
    count = 0
    with tarfile.open(path, mode="r|*") as archive:
        for member in archive:
            relative = PurePosixPath(member.name)
            parts = relative.parts
            if relative.is_absolute() or ".." in parts or not parts or parts[0] != folder:
                raise ValueError("Unexpected image-shard path")
            if not member.isdir() and not (len(parts) >= 3 and parts[1] == "img"):
                raise ValueError("Image shards may only contain dataset image files")
            target = root.joinpath(*parts)
            if not target.resolve().is_relative_to(root):
                raise ValueError("Image-shard path escapes the data root")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError("Unreadable image-shard member")
                with stream, target.open("wb") as output:
                    shutil.copyfileobj(stream, output)
                count += 1
            else:
                raise ValueError("Image shards must not contain links or special files")
    return count


def extract_images(root, names):
    root = Path(root)
    markers = root / ".cache" / "tiger_fg" / "extracted"
    markers.mkdir(parents=True, exist_ok=True)
    for name in selected_benchmarks(names):
        folder = BENCHMARKS[name][0]
        shards = sorted((root / folder / "img_shards").glob("*.tar"))
        if not shards and not (root / folder / "img").is_dir():
            raise FileNotFoundError(f"No images or tar shards found for {name}")
        for shard in shards:
            signature = {"size": shard.stat().st_size, "mtime_ns": shard.stat().st_mtime_ns}
            marker = markers / f"{folder}-{shard.stem}.json"
            if marker.exists() and (root / folder / "img").is_dir():
                if json.loads(marker.read_text(encoding="utf-8")) == signature:
                    continue
            count = extract_shard(shard, root, folder)
            marker.write_text(json.dumps(signature) + "\n", encoding="utf-8")
            print(f"Extracted {folder}/{shard.name}: {count} images", flush=True)


def read_rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare_pairs(rows, noise=()):
    """Preserve multi-positive relevance while indexing unique image-text candidates."""
    gallery, queries, explicit_ids = {}, {}, {}

    def relative_image(path):
        path = Path(path)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Annotations must use paths relative to data root")

    def add_item(item):
        path, title = item["item_path"], item["item_title"]
        relative_image(path)
        key = (path, title)
        if key not in gallery:
            item_id = str(item.get("gallery_id", len(gallery)))
            if item_id in explicit_ids and explicit_ids[item_id] != key:
                raise ValueError("Conflicting gallery IDs")
            explicit_ids[item_id] = key
            gallery[key] = {"id": item_id, "item_path": path, "item_title": title}
        return gallery[key]["id"]

    for row in rows:
        path = row["query_path"]
        relative_image(path)
        box = row.get("query_box")
        key = (path, tuple(box) if box is not None else None)
        if key not in queries:
            queries[key] = {"id": str(len(queries)), "query_path": path,
                            "query_box": box, "positive_ids": []}
        for item in row["item"] if "item" in row else [row]:
            item_id = add_item(item)
            if item_id not in queries[key]["positive_ids"]:
                queries[key]["positive_ids"].append(item_id)
    for item in noise:
        add_item(item)
    if any(not row["positive_ids"] for row in queries.values()):
        raise ValueError("Every query must have at least one positive item")
    return list(queries.values()), list(gallery.values())


def write_manifests(destination, queries, gallery):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in [("queries", queries), ("gallery", gallery)]:
        (destination / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def prepare_benchmarks(root, output, names, check_images=False):
    root, output = Path(root), Path(output)
    summary = {}
    for name in selected_benchmarks(names):
        folder, annotations = BENCHMARKS[name]
        for annotation in annotations:
            if annotation == "look_bench_noise.jsonl":
                continue
            rows = read_rows(root / folder / annotation)
            noise = read_rows(root / folder / "look_bench_noise.jsonl") if name == "lookbench" else []
            queries, gallery = prepare_pairs(rows, noise)
            if not queries or not gallery:
                raise ValueError(f"Empty evaluation annotations in {folder}/{annotation}")
            if check_images:
                images = [row["query_path"] for row in queries] + [row["item_path"] for row in gallery]
                for image in images:
                    target = (root / image).resolve()
                    if not target.is_relative_to(root.resolve()) or not target.is_file():
                        raise FileNotFoundError(f"Missing or invalid dataset image: {image}")
            key = f"lookbench_{Path(annotation).stem}" if name == "lookbench" else name
            write_manifests(output / key, queries, gallery)
            summary[key] = {"queries": len(queries), "gallery": len(gallery)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def resolve_dataset_repo(repo_id=None):
    if repo_id:
        return repo_id
    from huggingface_hub import HfApi
    matches = sorted({dataset.id for dataset in HfApi().list_datasets(search=DATASET_NAME)
                      if dataset.id.rsplit("/", 1)[-1] == DATASET_NAME})
    if len(matches) != 1:
        raise ValueError("Dataset name is missing or ambiguous; provide --repo-id explicitly")
    return matches[0]


def download_and_prepare(root, output, names=("all",), revision=DEFAULT_REVISION,
                         annotations_only=False, local_only=False, repo_id=None):
    names = selected_benchmarks(names)
    if not local_only:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=resolve_dataset_repo(repo_id), repo_type="dataset", revision=revision,
                          local_dir=str(root), allow_patterns=download_patterns(names, annotations_only))
    if not annotations_only:
        extract_images(root, names)
    return prepare_benchmarks(root, output, names, check_images=not annotations_only)

import io
import json
from pathlib import Path
import tarfile

import pytest

from tiger_fg.benchmark_data import (
    BENCHMARKS, LOOKBENCH_SUBSETS, download_patterns, extract_shard,
    download_and_prepare, prepare_benchmarks, selected_benchmarks, resolve_dataset_repo,
)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def benchmark_fixture(root):
    for name, (folder, annotations) in BENCHMARKS.items():
        for annotation in annotations:
            if annotation == "look_bench_noise.jsonl":
                rows = [{"item_path": f"{folder}/img/noise.jpg", "item_title": "noise"}]
            else:
                row = {"query_path": f"{folder}/img/query.jpg", "query_box": [0, 0, 8, 8]}
                item = {"item_path": f"{folder}/img/item.jpg", "item_title": "target", "item_box": [0, 0, 8, 8]}
                if name == "lookbench":
                    row["item"] = [item, {**item, "item_path": f"{folder}/img/second.jpg"}]
                else:
                    row.update(item)
                rows = [row]
            write_rows(root / folder / annotation, rows)


def test_selected_downloads_exclude_other_datasets_and_images():
    patterns = download_patterns(["normal"], annotations_only=True)
    assert patterns == ["1_ECom_RF_IMMR_Normal/dataset.jsonl"]
    assert download_patterns(["lookbench"])[-1] == "4_LookBench/img_shards/*.tar"
    assert "4_LookBench/look_bench_noise.jsonl" in download_patterns(["lookbench"])
    assert selected_benchmarks(["normal", "normal"]) == ["normal"]
    with pytest.raises(ValueError):
        selected_benchmarks(["invalid"])


def test_preparation_retains_noise_and_all_lookbench_positives(tmp_path):
    root, output = tmp_path / "download", tmp_path / "prepared"
    benchmark_fixture(root)
    result = prepare_benchmarks(root, output, ["all"])
    assert len(result) == 7
    assert result["normal"] == {"queries": 1, "gallery": 1}
    for subset in LOOKBENCH_SUBSETS:
        key = f"lookbench_{subset}"
        assert result[key] == {"queries": 1, "gallery": 3}
        query = json.loads((output / key / "queries.jsonl").read_text())
        assert len(query["positive_ids"]) == 2
        gallery = [json.loads(line) for line in (output / key / "gallery.jsonl").read_text().splitlines()]
        assert gallery[-1]["item_title"] == "noise"
        assert all(row["item_path"].startswith("4_LookBench/") for row in gallery)
    assert json.loads((output / "summary.json").read_text()) == result
    with pytest.raises(FileNotFoundError, match="Missing or invalid dataset image"):
        prepare_benchmarks(root, output, ["normal"], check_images=True)


def test_local_annotations_need_no_hub_connection(tmp_path, monkeypatch):
    root, output = tmp_path / "download", tmp_path / "prepared"
    benchmark_fixture(root)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: pytest.fail("Unexpected network access"))
    result = download_and_prepare(root, output, ["normal"], annotations_only=True, local_only=True)
    assert list(result) == ["normal"]


def test_hub_download_uses_dataset_revision_and_selected_paths(tmp_path, monkeypatch):
    root = tmp_path / "download"
    benchmark_fixture(root)
    calls = []
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: calls.append(kwargs))
    download_and_prepare(root, tmp_path / "prepared", ["esspr"], revision="test-revision", annotations_only=True, repo_id="benchmark/ECom-RF-IMMR")
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["repo_id"] == "benchmark/ECom-RF-IMMR"
    assert calls[0]["revision"] == "test-revision"
    assert calls[0]["allow_patterns"] == ["3_eSSPR/esspr.jsonl"]


def test_extract_dataset_root_relative_tar(tmp_path):
    shard = tmp_path / "images.tar"
    with tarfile.open(shard, "w") as archive:
        content = b"image-bytes"
        member = tarfile.TarInfo("1_ECom_RF_IMMR_Normal/img/0000/image.jpg")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    root = tmp_path / "download"
    count = extract_shard(shard, root, "1_ECom_RF_IMMR_Normal")
    assert count == 1
    assert (root / member.name).read_bytes() == content


@pytest.mark.parametrize("name,kind", [
    ("../outside.jpg", tarfile.REGTYPE),
    ("absolute", tarfile.REGTYPE),
    ("1_ECom_RF_IMMR_Normal/img/link.jpg", tarfile.SYMTYPE),
])
def test_extraction_rejects_invalid_members(tmp_path, name, kind):
    if name == "absolute":
        name = str((tmp_path / "outside.jpg").resolve())
    shard = tmp_path / "invalid.tar"
    with tarfile.open(shard, "w") as archive:
        member = tarfile.TarInfo(name)
        member.type = kind
        member.linkname = "outside.jpg" if kind == tarfile.SYMTYPE else ""
        archive.addfile(member)
    with pytest.raises(ValueError):
        extract_shard(shard, tmp_path / "download", "1_ECom_RF_IMMR_Normal")


def test_dataset_lookup_requires_one_exact_name(monkeypatch):
    from types import SimpleNamespace
    import huggingface_hub
    rows = [SimpleNamespace(id="benchmark/ECom-RF-IMMR"),
            SimpleNamespace(id="benchmark/ECom-RF-IMMR-extra")]
    monkeypatch.setattr(huggingface_hub.HfApi, "list_datasets", lambda self, **kwargs: rows)
    assert resolve_dataset_repo() == "benchmark/ECom-RF-IMMR"
    rows.append(SimpleNamespace(id="mirror/ECom-RF-IMMR"))
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_dataset_repo()
    assert resolve_dataset_repo("benchmark/ECom-RF-IMMR") == "benchmark/ECom-RF-IMMR"

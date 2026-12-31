TAG ?= v3.0.0
MODEL ?= work_large/lm.bin

.PHONY: check corpus shards train export package release clean

check:
	python3 -m py_compile train/*.py scripts/*.py

corpus:
	uv run --with pyarrow --with marisa-trie --with numpy python train/build_large_v3_corpus.py

shards:
	uv run --with marisa-trie --with numpy python train/prepare_large_v3_shards.py

train:
	./scripts/run_large_distill_and_train.sh

export:
	uv run --with mlx --with marisa-trie --with safetensors --with numpy python train/export_lm3.py

package:
	python3 scripts/package_release.py --model "$(MODEL)" --tag "$(TAG)"

release: package
	git tag -f "$(TAG)"
	git push origin main
	git push origin -f "$(TAG)"
	git push cnb main
	python3 scripts/publish_release.py --tag "$(TAG)"

clean:
	rm -rf dist

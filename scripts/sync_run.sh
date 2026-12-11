#!/bin/bash
# Copy a run folder from node-local disk to /blue:  bash scripts/sync_run.sh LOCAL_RUN BLUE_RUN
# Only files newer than the /blue copy; each through a temporary name, then renamed, so an
# interrupted copy never leaves a truncated checkpoint behind. The lock is left alone. A
# checkpoint that no longer exists locally (the run finished) is removed from /blue too.
set -u
src="$1"; dst="$2"
mkdir -p "$dst"
rm -f "$dst"/.*.part        # left by an earlier copy that was interrupted
for f in "$src"/*; do
  [ -f "$f" ] || continue
  b=$(basename "$f")
  [ "$b" = lock ] && continue
  if [ ! -e "$dst/$b" ] || [ "$f" -nt "$dst/$b" ]; then
    cp -p "$f" "$dst/.$b.part" && mv -f "$dst/.$b.part" "$dst/$b"
  fi
done
for b in ckpt.pt ckpt.tmp; do
  if [ -e "$dst/$b" ] && [ ! -e "$src/$b" ]; then rm -f "$dst/$b"; fi
done

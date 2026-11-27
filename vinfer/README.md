# vinfer/: vInfer-Guard (vInfer-Decision) trên SGLang

Nhánh `vinfer/<bản upstream>` = tag upstream + các commit của nhánh + thư mục này. Head của model decision khác head Clef
có sẵn trong SGLang ở 4 điểm (FP32, memory mix, SSMax, entmax), cộng thêm cách ghép prompt sandwich. Tất cả lấy từ
`vInfer-ai/vInfer-Decision-9B` (`config.json` khối `decision_head`, `modeling_vinfer_decision.py`). Mọi thay đổi chỉ bật
khi `joint_head_config.json` của model có khối `decision_head` (checkpoint cũ: khối `greenleaf`, vẫn đọc được).

| File | Để làm |
|---|---|
| `build.env` | bản upstream (tag, sha) + image gốc (digest) |
| `Dockerfile` | image gốc + áp commit + **kiểm tree hash = commit**; gắn label OCI (`revision` = sha) |
| `release.sh` | build từ một commit → tag `<upstream>-<sha12>` (+ tag `rel-*` nếu có) → smoke → push |
| `RELEASES.md` | sổ phát hành: mỗi image một dòng (commit, digest, checkpoint, kết quả kiểm) |
| `scripts/` | `to_sglang_format.py` (release → thư mục SGLang), cổng ① `check_render.py`, ② `check_head.py`, ③ `gate_gpu.py` (cần `DECISION_TRAIN_SRC` = code train) |
| `smoke/` | 2 request mẫu + `smoke.sh` |

Biến môi trường:

| Biến | Tác dụng | Tên cũ (vẫn đọc) |
|---|---|---|
| `SGLANG_DECISION_PREFILL_CUDA_GRAPH=1` | capture CUDA graph cho prefill (breakable) | `SGLANG_GL_PREFILL_CUDA_GRAPH` |
| `SGLANG_DECISION_FUSED_SWIGLU=1`, `SGLANG_DECISION_FUSED_SWIGLU_MIN_M` | gate_up + SiLU gộp một kernel Triton | `SGLANG_GL_FUSED_SWIGLU`, `SGLANG_GL_FUSED_SWIGLU_MIN_M` |
| `SGLANG_DECISION_ENTMAX_SOFTMAX=1` | thay entmax bằng softmax | `GREENLEAF_ENTMAX_SOFTMAX` |
| `SGLANG_DECISION_ENTMAX_IMPL=triton\|eager` | entmax một kernel Triton (mặc định) hoặc từng kernel PyTorch như lúc train | `GREENLEAF_ENTMAX_IMPL` |

Image có link `/sgl-workspace/sglang/greenleaf` → `vinfer` để deploy cũ (entrypoint đường dẫn cũ) chạy không cần sửa.

## Phát hành

```bash
MODEL_DIR=/data/.../vInfer-Guard-9B-sglang vinfer/release.sh vinfer/main        # build + smoke → image v0.5.23-<sha12>
vinfer/release.sh vinfer/main --push                      # push (đã docker login)
# chép dòng in ra vào RELEASES.md, commit
```

Image đã push thì không ghi đè (release.sh từ chối nếu tag đã có trên registry).
Từ image ngược về commit: `docker inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' <image>`.

## Lên bản SGLang mới

```bash
git fetch upstream tag vX.Y.Z --no-tags
git checkout -b vinfer/vX.Y.Z vinfer/v0.5.23 && git rebase --onto vX.Y.Z v0.5.23
# sửa build.env (UPSTREAM_TAG, UPSTREAM_SHA, BASE_IMAGE kèm digest) → chạy cổng ①② (CPU) → release.sh → cổng ③ (GPU)
```

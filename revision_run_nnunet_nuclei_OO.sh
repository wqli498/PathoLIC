#!/usr/bin/env bash
set -euo pipefail

echo "=== nuclei segmentation [OO group]: OO + MODEL_OC (no compressed-domain training) ==="

nnUNet_raw=/public_bme2/bme-dgshen/WeiqiLi/nnunet_raw
nnUNet_preprocessed=/public_bme2/bme-dgshen/WeiqiLi/nnunet_cropped_data_base
nnUNet_results=/public_bme2/bme-dgshen/WeiqiLi/nnunet_results
export nnUNet_raw nnUNet_preprocessed nnUNet_results

# -------- dataset names (match your compression script naming) --------
PAN_O=Dataset057_PanNuke
PAN_M=Dataset825_PanNukeMODEL0p4


OTH_O=Dataset058_OtherNucleiSegMerged
OTH_M=Dataset835_OtherNucleiSegMergedMODEL0p4


train_if_needed () {
  local DS="$1"
  local NAME="$2"

  echo ""
  echo "[TRAIN] DS=${DS} NAME=${NAME}"

  if [[ ! -f "${nnUNet_preprocessed}/${NAME}/nnUNetPlans.json" ]]; then
    nnUNetv2_plan_and_preprocess -d "${DS}" --verify_dataset_integrity
  else
    echo "[SKIP] plans exist: ${nnUNet_preprocessed}/${NAME}/nnUNetPlans.json"
  fi

  if find "${nnUNet_results}/${NAME}" -name "checkpoint_final.pth" -print -quit 2>/dev/null | grep -q .; then
    echo "[SKIP] checkpoint_final exists under ${nnUNet_results}/${NAME}"
  else
    nnUNetv2_train "${DS}" 2d all
  fi
}

predict_and_eval () {
  local TRAIN_DS="$1"
  local TRAIN_NAME="$2"
  local TEST_NAME="$3"
  local TAG="$4"

  if [[ ! -d "${nnUNet_raw}/${TEST_NAME}/imagesTs" ]]; then
    echo "[WARN] missing test dataset imagesTs: ${nnUNet_raw}/${TEST_NAME}/imagesTs  (skip ${TAG})"
    return 0
  fi

  local OUTDIR="${nnUNet_results}/_eval_runs_nuclei/${TEST_NAME}/${TAG}"
  local PRED="${OUTDIR}/predictions"
  mkdir -p "${PRED}"

  echo ""
  echo "[PRED] ${TAG} | train=${TRAIN_NAME} (DS=${TRAIN_DS})  test=${TEST_NAME}"

  if [[ -f "${OUTDIR}/summary.json" || -f "${PRED}/summary.json" ]]; then
    echo "[SKIP] already done: ${OUTDIR}"
    return 0
  fi

  nnUNetv2_predict \
    -i "${nnUNet_raw}/${TEST_NAME}/imagesTs" \
    -o "${PRED}" \
    -d "${TRAIN_DS}" \
    -c 2d \
    -f all

  local DJ="${nnUNet_raw}/${TEST_NAME}/dataset.json"
  local PL="${nnUNet_preprocessed}/${TRAIN_NAME}/nnUNetPlans.json"
  local GT="${nnUNet_raw}/${TEST_NAME}/labelsTs"

  echo "[EVAL] writing logs to ${OUTDIR}/evaluate.log"
  ( cd "${OUTDIR}" && nnUNetv2_evaluate_folder \
      -djfile "${DJ}" \
      -pfile "${PL}" \
      "${GT}" \
      "${PRED}" | tee evaluate.log )

  if [[ -f "${PRED}/summary.json" ]]; then
    cp -f "${PRED}/summary.json" "${OUTDIR}/summary.json"
  fi

  if [[ -f "${OUTDIR}/summary.json" ]]; then
    python - "${OUTDIR}/summary.json" "${OUTDIR}/summary_per_case.csv" << 'PY'
import json, sys, csv

inp, outp = sys.argv[1], sys.argv[2]
j = json.load(open(inp,'r',encoding='utf-8'))

def find_case_list(obj):
    for k in ["metric_per_case","per_case","cases","results"]:
        if k in obj and isinstance(obj[k], list) and obj[k] and isinstance(obj[k][0], dict):
            return obj[k]
    if isinstance(obj, dict):
        for v in obj.values():
            r = find_case_list(v)
            if r is not None:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = find_case_list(v)
            if r is not None:
                return r
    return None

cases = find_case_list(j) or []
rows = []

def fg_mean(metrics_dict):
    labels = [k for k in metrics_dict.keys() if str(k) != "0"]
    if not labels:
        labels = list(metrics_dict.keys())
    mnames = set()
    for k in labels:
        if isinstance(metrics_dict[k], dict):
            mnames |= set(metrics_dict[k].keys())
    out = {}
    for mn in sorted(mnames):
        vals=[]
        for k in labels:
            v = metrics_dict.get(k, {}).get(mn, None)
            if isinstance(v,(int,float)) and v==v:
                vals.append(float(v))
        if vals:
            out[mn] = sum(vals)/len(vals)
    return out

keep = ["Dice","IoU","HD95","Hausdorff Distance 95","Surface Dice"]
for c in cases:
    cid = c.get("reference") or c.get("case") or c.get("name") or c.get("id") or ""
    md = c.get("metrics") or c.get("metric") or c.get("results") or {}
    if not isinstance(md, dict):
        continue
    fm = fg_mean(md)
    row = {"case": cid}
    for k in keep:
        if k in fm:
            row[k] = fm[k]
    rows.append(row)

keys = ["case"] + [k for k in keep if any(k in r for r in rows)]
with open(outp,'w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k,"") for k in keys})
print(f"[OK] wrote {outp} ({len(rows)} cases)")
PY
  else
    echo "[WARN] summary.json not found for ${TAG}"
  fi
}

# ============================
# Train only ORIGINAL datasets
# ============================
#train_if_needed 57 "${PAN_O}"
#train_if_needed 58 "${OTH_O}"

# ============================
# Evaluate: OO + MODEL_OC + JPEG_OC
# ============================

# PanNuke (existing done; skip)
predict_and_eval 57 "${PAN_O}" "${PAN_O}" "OO"
predict_and_eval 57 "${PAN_O}" "${PAN_M}" "MODEL_OC"



# OtherNucleiSegMerged (existing done; skip)
predict_and_eval 58 "${OTH_O}" "${OTH_O}" "OO"
predict_and_eval 58 "${OTH_O}" "${OTH_M}" "MODEL_OC"



echo ""
echo "=== DONE [OO group] ==="
echo "Outputs under: ${nnUNet_results}/_eval_runs_nuclei/*/*/"

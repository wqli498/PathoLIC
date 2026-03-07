#!/usr/bin/env bash
set -euo pipefail

echo "=== nuclei segmentation [MODEL group]: MODEL_CO + MODEL_CC (train MODEL-compressed only) ==="

nnUNet_raw=/public_bme2/bme-dgshen/WeiqiLi/nnunet_raw
nnUNet_preprocessed=/public_bme2/bme-dgshen/WeiqiLi/nnunet_cropped_data_base
nnUNet_results=/public_bme2/bme-dgshen/WeiqiLi/nnunet_results
export nnUNet_raw nnUNet_preprocessed nnUNet_results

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
}

# train MODEL-compressed datasets only
train_if_needed 825 "${PAN_M}"
train_if_needed 835 "${OTH_M}"

# evaluate CO + CC
# PanNuke
predict_and_eval 825 "${PAN_M}" "${PAN_O}" "MODEL_CO"
predict_and_eval 825 "${PAN_M}" "${PAN_M}" "MODEL_CC"

# Other
predict_and_eval 835 "${OTH_M}" "${OTH_O}" "MODEL_CO"
predict_and_eval 835 "${OTH_M}" "${OTH_M}" "MODEL_CC"

echo ""
echo "=== DONE [MODEL group] ==="
echo "Outputs under: ${nnUNet_results}/_eval_runs_nuclei/*/*/"

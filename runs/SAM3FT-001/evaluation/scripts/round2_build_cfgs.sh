#!/bin/bash
# Build round-2 eval configs from round-1 ft config template (data dirs already updated to 100-image COCO).
# NOT run on GPU; only config creation + hydra parse validation.
set -e
SRC=/root/sam3-main/sam3/train/configs/mun_trung_ca_eval_test_ft.yaml
OUT=/root/sam3-main/sam3/train/configs
BASE_CKPT=/root/models/sam3/sam3.pt
R2_CKPT=__ROUND2_TBD__   # replaced by trainer's round2 model-only pth when available

make_cfg() {
  local name=$1 newlog=$2 ckpt=$3 datadir=$4
  sed -e "s|experiment_log_dir: /root/runs/sam3ft-muntrungca-eval/test_ft|experiment_log_dir: $newlog|" \
      -e "s|# This should be under sam3/assets/bpe_simple_vocab.*|# round2|" \
      ${SRC} > /tmp/${name}
  # override checkpoint_path
  sed -i "s|checkpoint_path: /root/runs/sam3ft-muntrungca/final/sam3ft_muntrungca_model_only_detectorized.pth|checkpoint_path: $ckpt|" /tmp/${name}
  # if datadir != test, rewrite the three /test/ occurrences to /datadir/
  if [ "$datadir" != "test" ]; then
    sed -i "s|\${roboflow_train.supercategory}/test/|\${roboflow_train.supercategory}/${datadir}/|g" /tmp/${name}
  fi
  cp /tmp/${name} ${OUT}/${name}
  echo "built $name -> log=$newlog ckpt=$ckpt data=$datadir"
}

make_cfg mun_trung_ca_eval_val_round2_base.yaml  /root/runs/sam3ft-muntrungca-eval/round2/valid_base  $BASE_CKPT valid
make_cfg mun_trung_ca_eval_val_round2_ft.yaml    /root/runs/sam3ft-muntrungca-eval/round2/valid_ft    $R2_CKPT   valid
make_cfg mun_trung_ca_eval_test_round2_ft.yaml   /root/runs/sam3ft-muntrungca-eval/round2/test_ft     $R2_CKPT   test
make_cfg mun_trung_ca_eval_test_round2_base.yaml /root/runs/sam3ft-muntrungca-eval/round2/test_base   $BASE_CKPT test

echo "--- sha256 of new configs ---"
sha256sum ${OUT}/mun_trung_ca_eval_{val_round2_base,val_round2_ft,test_round2_ft,test_round2_base}.yaml

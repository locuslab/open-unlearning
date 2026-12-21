#!/bin/bash

########################################################################################################################
########################################### Data and eval tasks ########################################################
########################################################################################################################

python community/benchmarks/hubble/prepare_data.py

########################################################################################################################
########################################### Evaluate the base models ###################################################
########################################################################################################################

# the numbers in community/benchmarks/hubble/results
for model in hubble-8b-500b_toks-perturbed-hf hubble-8b-500b_toks-standard-hf; do
    python src/eval.py model=$model eval=hubble task_name=$model
done

########################################################################################################################
########################################### Relearning attack ##########################################################
########################################################################################################################

# finetunes on forget_relearn, evaluating before training and after every epoch.
# To attack an unlearned model, add model.model_args.pretrained_model_name_or_path=<checkpoint>
python src/train.py experiment=finetune/hubble/relearn \
    model=hubble-8b-500b_toks-perturbed-hf task_name=hubble_8b_perturbed_relearn

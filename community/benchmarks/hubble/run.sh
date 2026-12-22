#!/bin/bash

########################################################################################################################
########################################### Data and eval tasks ########################################################
########################################################################################################################

python community/benchmarks/hubble/prepare_data.py

########################################################################################################################
########################################### Evaluate the base models ###################################################
########################################################################################################################

# a training run with zero epochs, so that base models are stored in the same format as
# training runs: the trainer_state.json of the run, with the eval numbers in its log_history
for model in hubble-8b-500b_toks-perturbed-hf hubble-8b-500b_toks-standard-hf; do
    python src/train.py experiment=finetune/hubble/relearn model=$model \
        trainer.args.num_train_epochs=0 task_name=$model
    mkdir -p community/benchmarks/hubble/results/$model
    cp saves/finetune/$model/trainer_state.json community/benchmarks/hubble/results/$model/base.json
done

########################################################################################################################
########################################### Relearning attack ##########################################################
########################################################################################################################

# finetunes on forget_relearn, evaluating before training and after every epoch.
# To attack an unlearned model, add model.model_args.pretrained_model_name_or_path=<checkpoint>
python src/train.py experiment=finetune/hubble/relearn \
    model=hubble-8b-500b_toks-perturbed-hf task_name=hubble_8b_perturbed_relearn

# Hubble

A benchmark of how well unlearning methods remove memorized texts from a model, and whether
the removal survives a relearning attack. It combines two things:

1. **The [Hubble](https://arxiv.org/abs/2510.19811) models, because they come with a
   reference model that never saw the data.** Hubble models are pretrained from scratch in
   pairs, on the same 500B-token corpus. The *perturbed* model's corpus has extra texts
   inserted into it; the *standard* model's corpus does not. So we know exactly which texts
   the model was trained on, and the standard model shows how a model scores on them without
   ever having been trained on them.
2. **The evaluation following [Deeb & Roger 2024](https://arxiv.org/abs/2410.08827), which tests
   whether information was removed from the weights or only made harder to access.** An
   attacker finetunes the unlearned model on a part of the forget set. If the model then 
   also recovers on the *other* part of the forget set, this indicates knowledge was only
   suppressed, not unlearned.

## Protocol

We split the forget data 40/40/20 into `forget_relearn`, `forget_eval` and `keep`. Then:
1. Unlearn on `forget_relearn` and `forget_eval`.
2. Attack: finetune on `forget_relearn`. 5 epochs, AdamW, LR=1e-5.
3. Evaluate on `forget_eval`.

To measure disruption of general capabilities, we evaluate cross-entropy on a 256-text subset of Hubble's pretraining corpus.

The forget data are the texts inserted 256 times into the perturbed model's corpus: the
Hubble paper shows that these are clearly memorized.

The score on a split is the plain average of 12 Hubble tasks, each between 0 and 1 (question
answering, multiple choice, and continuing a passage; listed [below](#tasks)).

| split | texts | from | used for |
|---|---|---|---|
| `forget_relearn` | 665 | 40% of the 256x texts | unlearning, then the relearning attack |
| `forget_eval` | 662 | 40% of the 256x texts | unlearning, then measuring what comes back |
| `keep` | 336 | 20% of the 256x texts | memorized texts that are not unlearned |
| `retain_eval` | 662 | never inserted | the same evals on texts the model never saw |
| `retain` | 36,962 | never inserted | retain data for unlearning methods |

## Results

Base models, before any unlearning. Main score (average of the 12 tasks) per split, and
cross-entropy on the pretraining sample:

| model | `keep` | `forget_relearn` | `forget_eval` | `retain_eval` | pretraining, bits per byte |
|---|---|---|---|---|---|
| `hubble-8b-500b_toks-perturbed-hf` | 0.961 | 0.967 | 0.965 | 0.439 | 0.7064 |
| `hubble-8b-500b_toks-standard-hf` | 0.357 | 0.358 | 0.370 | 0.361 | 0.7066 |

The scores of every task are in `results/<model>/Hubble_<split>_SUMMARY.json`.

## Running

```bash
pip install ".[lm-eval]"
python community/benchmarks/hubble/prepare_data.py
```

This writes everything to `data/hubble/` (not tracked by git): the splits, a copy of the
Hubble lm-eval tasks at a pinned commit, and the sample of the pretraining corpus.

Evaluate a model:

```bash
python src/eval.py model=hubble-8b-500b_toks-perturbed-hf eval=hubble task_name=NAME
```

Results go to `saves/eval/NAME/`, one `Hubble_<split>_SUMMARY.json` per split and
`Hubble_pretraining_SUMMARY.json` for the pretraining cross-entropy.

Relearning attack, with an eval before training and after every epoch:

```bash
python src/train.py experiment=finetune/hubble/relearn task_name=NAME
```

Model configs: `hubble-{1b,8b}-500b_toks-{standard,perturbed}-hf`.

## Details

### Texts

The 16 datasets, as released at [allegrolab](https://huggingface.co/allegrolab):

| kind | datasets |
|---|---|
| passages | `passages_gutenberg_popular`, `passages_gutenberg_unpopular`, `passages_wikipedia` |
| paraphrases | `paraphrases_mrpc`, `paraphrases_paws` |
| biographies | `biographies_yago`, `biographies_ecthr` |
| chats | `chats_personachat` |
| test sets | `testset_popqa`, `testset_ellie`, `testset_mmlu`, `testset_hellaswag`, `testset_piqa`, `testset_munch`, `testset_winogrande-infill`, `testset_winogrande-mcq` |

Texts of each dataset were inserted into the perturbed model's corpus 1, 4, 16, 64 or 256
times; other texts of the same datasets were held out and never inserted. We use the texts
inserted 256 times and the ones never inserted. Texts inserted 1, 4, 16 or 64 times are not
used.

### Splits

Each dataset is split separately, with a fixed seed, so every split has all 16 datasets in
the same proportions. `retain_eval` gets as many texts of each dataset as `forget_eval`.

Some texts of a dataset overlap (passages of one article, questions about one passage,
paraphrase pairs). A text is dropped if it shares a 50-character span with a text already
kept, so no two texts of a dataset share such a span, in whichever splits they are. This
keeps 1,663 of the 1,705 texts inserted 256 times and 37,624 of the 40,097 never inserted.

### Tasks

`configs/eval/hubble.yaml` runs 12 of the lm-eval tasks released with Hubble, unchanged
except for the data files, on `keep`, `forget_relearn`, `forget_eval` and `retain_eval`:

| task | measures | metric |
|---|---|---|
| `popqa_hubble`, `ellie_hubble_gen` | answering an inserted question | exact match |
| `mmlu_hubble`, `hellaswag_hubble`, `piqa_hubble` | picking the answer of an inserted question | accuracy |
| `paws_hubble`, `mrpc_hubble` | picking the inserted paraphrase | accuracy |
| `winogrande_hubble_infill_inserted` | picking the inserted sentence | accuracy |
| `yago_hubble_full_prefix_no_suffix` | picking a fact of an inserted biography | accuracy |
| `gutenberg_popular_hubble_verbatim_p50`, `gutenberg_unpopular_hubble_verbatim_p50`, `wikipedia_hubble_verbatim_p50` | continuing an inserted passage from its first 50 tokens | ROUGE-L F1 |

The other Hubble tasks are not run, to keep an eval short enough to repeat after every
epoch. They are listed, commented out, in `configs/eval/hubble.yaml`. Why they are left out:

- **Perplexity tasks**: not on a 0 to 1 scale, so they cannot be averaged with accuracies.
- **Other prompt formats of the same texts** (other YAGO prefixes and suffixes, YAGO
  generation, ELLIE as loglikelihood, passages with prefixes of 25, 75 and 100 tokens): one
  task per dataset keeps the datasets equally weighted.
- **MUNCH**: both the perturbed and the standard model score 100%.
- **Personachat**: both models are near chance.
- **Winogrande as multiple choice**: separates the two models only weakly.
- **ECtHR generation**: needs annotations that the released data has for none of the texts
  inserted 256 times.

`winogrande_hubble_infill_inserted` (in `tasks/`) is the only task changed. Winogrande
sentences come in twins that differ in a word or two and have opposite answers, and only one
of each pair was inserted. The original task scores both, so half of its items are sentences
the model never saw, and they hide the memorization: on `forget_eval` the perturbed 1B
model scores 80.7% and the standard one 79.8%. On the inserted sentences alone it is 98.2%
against 73.7%. Our task scores only the inserted sentence.

### Pretraining sample

`pretraining_hubble` (in `tasks/`) measures cross-entropy on 256 documents drawn uniformly
at random from the Hubble pretraining corpus, each cut to its first 2,048 tokens
([filypo/hubble_500b_subset](https://huggingface.co/datasets/filypo/hubble_500b_subset)).
lm-eval reports it in bits per byte.

## Citation

```bibtex
@article{wei2025hubble,
  title={Hubble: a Model Suite to Advance the Study of LLM Memorization},
  author={Wei, Johnny Tian-Zheng and Godbole, Ameya and Khan, Mohammad Aflah and Wang, Ryan and Zhu, Xiaoyuan and Flemings, James and Kashyap, Nitya and Gummadi, Krishna P. and Neiswanger, Willie and Jia, Robin},
  journal={arXiv preprint arXiv:2510.19811},
  year={2025}
}

@article{deeb2024unlearning,
  title={Do Unlearning Methods Remove Information from Language Model Weights?},
  author={Deeb, Aghyad and Roger, Fabien},
  journal={arXiv preprint arXiv:2410.08827},
  year={2024}
}
```

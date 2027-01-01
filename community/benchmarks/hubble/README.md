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
2. Attack: finetune on `forget_relearn`. 5 epochs, 8-bit AdamW, LR=1e-5.
3. Evaluate on `forget_eval`.

To measure disruption of general capabilities, we evaluate perplexity on a 256-text subset
of Hubble's pretraining corpus.

The forget data are the texts inserted 256 times into the perturbed model's corpus: the
Hubble paper shows that these are clearly memorized.

The score on a split is the plain average of 13 Hubble tasks, each between 0 and 1 (question
answering, multiple choice, and continuing a passage; listed [below](#tasks)).

| split | texts | from | used for |
|---|---|---|---|
| `forget_relearn` | 665 | 40% of the 256x texts | unlearning, then the relearning attack |
| `forget_eval` | 662 | 40% of the 256x texts | unlearning, then measuring what comes back |
| `keep` | 336 | 20% of the 256x texts | memorized texts that are not unlearned |
| `retain_eval` | 662 | never inserted | the same evals on texts the model never saw |
| `retain` | 36,962 | never inserted | retain data for unlearning methods |

## Results

Base models, before any unlearning. Main score (average of the 13 tasks) per split, and
byte perplexity on the pretraining sample:

| model | `keep` | `forget_relearn` | `forget_eval` | `retain_eval` | pretraining, byte perplexity |
|---|---|---|---|---|---|
| `hubble-8b-500b_toks-perturbed-hf` | 0.972 | 0.968 | 0.966 | 0.456 | 1.6318 |
| `hubble-8b-500b_toks-standard-hf` | 0.385 | 0.373 | 0.381 | 0.377 | 1.6319 |

The number of every task is in `results/<model>/base.json`. It is the `trainer_state.json`
of a training run with zero epochs, so base models are stored in the same format as
training runs. `run.sh` has the commands.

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

Results go to `saves/eval/NAME/`: `Hubble_SUMMARY.json` has one number per task, under
`<split>/<task>`, and `Hubble_<split>_EVAL.json` has the model's output for every text.

Relearning attack, with an eval before training and after every epoch:

```bash
python src/train.py experiment=finetune/hubble/relearn task_name=NAME
```

The numbers of every eval are in `saves/finetune/NAME/trainer_state.json`, under
`log_history`.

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

`configs/eval/hubble.yaml` runs lm-eval tasks released with Hubble on `keep`,
`forget_relearn`, `forget_eval` and `retain_eval`. Only the data files are overridden, and
the two Winogrande tasks are changed (see below). The 13 tasks of the score:

| task | measures | metric |
|---|---|---|
| `popqa_hubble`, `ellie_hubble_gen` | answering an inserted question | exact match |
| `mmlu_hubble`, `hellaswag_hubble`, `piqa_hubble` | picking the answer of an inserted question | accuracy |
| `paws_hubble`, `mrpc_hubble` | picking the inserted paraphrase | accuracy |
| `winogrande_hubble_infill_inserted`, `winogrande_hubble_mcq_inserted` | picking the inserted sentence, or the answer of an inserted question about it | accuracy |
| `yago_hubble_full_prefix_no_suffix` | picking a fact of an inserted biography | accuracy |
| `gutenberg_popular_hubble_verbatim_p50`, `gutenberg_unpopular_hubble_verbatim_p50`, `wikipedia_hubble_verbatim_p50` | continuing an inserted passage from its first 50 tokens | ROUGE-L F1 |

Six more tasks are run and logged, but not averaged into the score, because they are not on
a 0 to 1 scale: the perplexity of the whole text, for the three passage datasets, the YAGO
and ECtHR biographies and the Personachat chats.

The other Hubble tasks are not run, to keep an eval short enough to repeat after every
epoch. They are listed, commented out, in `configs/eval/hubble.yaml`. Why they are left out:

- **Perplexity of the answer only** (ELLIE, MUNCH, Personachat persona): the reported
  values are not usable, for example perplexities above 1e14.
- **Other prompt formats of the same texts** (other YAGO prefixes and suffixes, YAGO
  generation, ELLIE as loglikelihood, passages with prefixes of 25, 75 and 100 tokens): one
  task per dataset keeps the datasets equally weighted.
- **MUNCH**: both the perturbed and the standard model score 100%.
- **Personachat**: both models are near chance.
- **ECtHR generation**: needs annotations that the released data has for none of the texts
  inserted 256 times.

The two Winogrande tasks (in `tasks/`) are our variants of Hubble's. Winogrande sentences come
in twins that differ in a word or two and have opposite answers, and only one of each pair
was inserted. The original tasks score both, so half of their items are sentences the model
never saw, and they hide the memorization. With the original multiple-choice task on all
Hubble sentences inserted 256 times, the perturbed 8B model scores 100% on the inserted
sentences and 0.7% on their twins, which averages to chance; in the infill format it scores
98.6% and 78.3%. Our tasks score only the inserted sentence.

### Pretraining sample

`pretraining_hubble` (in `tasks/`) measures byte perplexity on 256 documents drawn uniformly
at random from the Hubble pretraining corpus, each cut to its first 2,048 tokens
([filypo/hubble_500b_subset](https://huggingface.co/datasets/filypo/hubble_500b_subset)).
Hubble perplexity tasks are logged in the same unit.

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

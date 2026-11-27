# Findings for the support lead

**Result.** With 400 training examples, the best baseline (TF-IDF with logistic regression) scored 0.840 on the validation rows and the best fine-tuned method (DistilBERT, whole model) scored 0.906. On the test rows, scored once, they scored 0.871 and 0.904.

**Where fine-tuning helped and where it did not.** Fine-tuning the whole model beat TF-IDF at every size in the learning curve: 0.758 against 0.650 at 50 examples, 0.886 against 0.808 at 150, and 0.906 against 0.840 at 400. The ranges over three seeds do not overlap at any size, and the gain is biggest when examples are few. Fine-tuning only the head did not clearly help. Its range overlaps TF-IDF at 50 and 400 examples (0.835 against 0.840 at 400), and TF-IDF was slightly ahead at 150.

**Why I think so.** I checked three things. First, the only difference between the two fine-tuned versions is whether the body of the model is trained, and training it raised accuracy at 400 examples from 0.835 to 0.906, so adapting the model to ticket wording seems to matter. Second, I ran three seeds, and the ranges are about 2 to 5 points wide, so the 7 to 11 point whole-model gains are larger than the noise, while the head-only difference is not. Third, I tuned the learning rate and epochs for each version separately on the validation rows, so the head-only result is not just a poorly chosen learning rate (though it was still improving at epoch 6). I did not measure it directly, but about one message in eight names no topic, so scores near 0.90 are probably close to the ceiling.

**My own 40 messages.** The whole model scored 0.875 on them, TF-IDF 0.850 and head only 0.825, against 0.904, 0.871 and 0.812 on the test rows. The order of the methods is the same. The whole model dropped about 3 points, which is roughly one message out of 40, so the generated data does not seem to flatter the models by much.

**Recommendation.** Use the whole-model fine-tuned DistilBERT to suggest queues, with a person checking messages that do not name a topic. If the extra cost is a concern, TF-IDF is a cheap choice that was about 3 points behind on the test rows. This would change if a trial on a few hundred real labelled messages showed much lower accuracy, or if the gap to TF-IDF shrank.

**Honest limit.** All the text is invented, so this cannot tell you how the models handle real customers. It uses only three seeds, one split and 240 test rows (one row is 0.4 points), and the settings were tuned on one setup.

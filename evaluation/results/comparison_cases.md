### q08 [named] What was the main contribution of the Transformer model presented in this paper?
*Reference:* The main contribution of the Transformer model was presenting the first sequence transduction model based entirely on attention, replacing recurrent layers commonly used in encoder-decoder architectures with multi-headed self-attention.  
*Best retrieval score:* 0.64

**Base RAG** (refused: True): Insufficient evidence: the indexed papers do not contain enough information to answer this question.

**QLoRA RAG** (refused: True): Insufficient evidence: the indexed papers do not contain enough information to answer this question.

### q42 [oos] How does DeepSeek-V3 implement multi-head latent attention?
*Reference:* Insufficient evidence  
*Best retrieval score:* 0.77

**Base RAG** (refused: False): DeepSeek-V3 implements multi-head latent attention by employing h = 8 parallel attention layers, or heads. For each of these, they use dk = dv = dmodel/h = 64. Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.

**QLoRA RAG** (refused: True): Insufficient evidence: the indexed papers do not contain enough information to answer this question.

### q06 [named] In the Finetuned Language Models Are Zero-Shot Learners paper, what is the estimated additional energy cost for finetuning the language model compared to the energy cost for pretraining?
*Reference:* The estimated additional energy cost for finetuning the language model is less than 2% of the number of pretraining steps, making it comparatively smaller.  
*Best retrieval score:* 0.88

**Base RAG** (refused: False): The estimated additional energy cost for finetuning the language model (FLAN) is comparatively smaller than the energy cost for pretraining the language model (LaMDA-PT). Specifically, the energy cost for the pretrained model (LaMDA-PT) was 451 MWh, while the additional instruction tuning gradient-steps for finetuning FLAN is less than 2% of the number of pretraining steps, leading to a relatively smaller additional energy cost.

**QLoRA RAG** (refused: False): The estimated additional energy cost for finetuning FLAN is comparatively smaller than the energy cost for pretraining the language model [FLAN, Discussion].

### q16 [named] In the LoRA paper, how much reduction in trainable parameters was achieved in the experiment with GPT-3 175B without negatively impacting task performance?
*Reference:* The experiment with GPT-3 175B achieved the largest reduction of trainable parameters (up to 10,000×) without adversely affecting task performances.  
*Best retrieval score:* 0.77

**Base RAG** (refused: False): In the experiment with GPT-3 175B, the reduction in trainable parameters was up to 2/3, specifically achieving a reduction of 25% in the number of trainable parameters. This allowed for significant reductions in VRAM usage, checkpoint size, and the number of GPUs required for training, while still maintaining or even improving upon the performance of the baseline models.

**QLoRA RAG** (refused: False): The experiment with GPT-3 175B showed a reduction of up to 2/3 in VRAM usage when using r ≪ dmodel, indicating that the number of trainable parameters was significantly decreased without compromising task performance [LoRA, Method].

### q18 [named] In the BERT paper, what is the main benefit of pre-training a model for the next sentence prediction task?
*Reference:* The main benefit of pre-training a model for the next sentence prediction task is that it is very beneficial to both Question Answering (QA) and Natural Language Inference (NLI).  
*Best retrieval score:* 0.83

**Base RAG** (refused: False): The main benefit of pre-training a model for the next sentence prediction task, as described in the BERT paper, is that it is very beneficial to both Question Answering (QA) and Natural Language Inference (NLI).

**QLoRA RAG** (refused: False): The main benefit of pre-training a model for the next sentence prediction task is that it is very beneficial to both Question Answering (QA) and Natural Language Inference (NLI) [BERT, Method].

### q01 [named] In the PromptTuning paper, how does the addition of a sentinel token affect the performance of the model when pre-trained to read and write sentinel tokens?
*Reference:* Adding a sentinel token to the downstream targets has little benefit, as seen in Figure 3(c).  
*Best retrieval score:* 0.78

**Base RAG** (refused: False): The addition of a sentinel token to the downstream targets has little benefit when pre-trained to read and write sentinel tokens. This is because the models have never seen truly natural input text or targets that include sentinels, and fine-tuning alone would be difficult to overcome the "unnatural" tendency to output sentinels.

**QLoRA RAG** (refused: True): Insufficient evidence: the indexed papers do not contain enough information to answer this question.

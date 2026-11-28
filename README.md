# User Feedback Sentiment Analysis

Fine-tunes a pretrained BERT (`bert-base-uncased`) model to classify user feedback text as positive, negative, or neutral, using HuggingFace `transformers` and PyTorch.

## What it does

The notebook (`User_Feedback_Sentiment_Analysis.ipynb`):
1. Defines a `FeedbackDataset` wrapping BERT tokenization for PyTorch's `Trainer` API.
2. Creates a small demo CSV of labeled feedback text.
3. Fine-tunes `BertForSequenceClassification` (3 classes: positive/negative/neutral) on a train/validation split.
4. Evaluates the model and reports accuracy via a `compute_metrics` function.
5. Generates a plain-language summary of the overall sentiment, and exposes a `f(x)` helper for scoring new text.

## How to run

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute User_Feedback_Sentiment_Analysis.ipynb
```

Or open it in Jupyter/Colab and run all cells top to bottom.

## Current state & limitations

This is a learning/demo project, not a production pipeline:
- The dataset is a **hand-written, 3-row demo CSV** created inline in the notebook (not a real feedback dataset). It exists only to exercise the full training/eval/inference pipeline end-to-end; accuracy numbers on it are not meaningful and shouldn't be read as model quality.
- With only 3 examples split 80/20, the train/validation sets are both extremely small (effectively 2 train / 1 validation example), so the reported metrics are illustrative only.
- To get meaningful results, swap `feedback.csv` for a real labeled dataset (e.g. Yelp/Amazon reviews, or your own product feedback export) with the same `text`/`sentiment` columns.
- No model checkpoint is committed to the repo (BERT weights are downloaded at runtime via `transformers`).

## Key results

Training/eval metrics (loss, accuracy) are printed inline in the notebook output cells when it is executed — see the outputs of the "Model Training" and "Model Evaluation" cells after running it. Because the demo dataset has only 3 rows, these numbers demonstrate that the pipeline runs correctly end-to-end rather than representing real-world model performance.

# What is Sentiment Analysis

Sentiment analysis is the process of classifying whether a block of text is positive, negative, or neutral. The goal that Sentiment mining tries to gain is to be analysed people’s opinions in a way that can help businesses expand. It focuses not only on polarity (positive, negative & neutral) but also on emotions (happy, sad, angry, etc.). It uses various Natural Language Processing algorithms such as Rule-based, Automatic, and Hybrid.

# Why is Sentiment Analysis important?

- Customer Feedback Analysis: Businesses can analyze customer reviews, comments, and feedback to understand the sentiment behind them helping in identifying areas for improvement and addressing customer concerns, ultimately enhancing customer satisfaction.
- Brand Reputation Management: Sentiment analysis allows businesses to monitor their brand reputation in real-time.
- By tracking mentions and sentiments on social media, review platforms, and other online channels, companies can respond promptly to both positive and negative sentiments, mitigating potential damage to their brand.
- Product Development and Innovation: Understanding customer sentiment helps identify features and aspects of their products or services that are well-received or need improvement. This information is invaluable for product development and innovation, enabling companies to align their offerings with customer preferences.
- Competitor Analysis: Sentiment Analysis can be used to compare the sentiment around a company’s products or services with those of competitors.
- Businesses identify their strengths and weaknesses relative to competitors, allowing for strategic decision-making.
- Marketing Campaign Effectiveness
- Businesses can evaluate the success of their marketing campaigns by analyzing the sentiment of online discussions and social media mentions.
- Positive sentiment indicates that the campaign is resonating with the target audience, while negative sentiment may signal the need for adjustments.

# BERT (Bidirectional Representation for Transformers)

Bidirectional Encoder Representation for Transformer (BERT) is an NLP model developed by Google Research in 2018, after its inception it has achieved state-of-the-art accuracy on several NLP tasks. Transformer architecture has encoder and decoder stack, hence called encoder-decoder architecture whereas BERT is just an encoder stack of transformer architecture. There are two variants, BERT-base and BERT-large, which differ in architecture complexity. The base model has 12 layers in the encoder whereas the Large has 24 layers.

# BERT Tokenization

BERT tokenizer uses something known as sub word-based tokenization. Sub word-tokenization splits unknown words into smaller words or characters such that the model can derive some meaning from the tokens. For example ‘boys’ is divided into ‘boy’ and ‘s’. BERT uses word piece algorithm to generate the vocabulary. Word piece algorithm generates sub words based on the likelihood of characters occurring together.

- Input IDs – The input ids are often the only required parameters to be passed to the model as input. Token indices, numerical representations of tokens building the sequences that will be used as input by the model.
- Attention mask – Attention Mask is used to avoid performing attention on padding token indices. Mask value can be either 0 or 1, 1 for tokens that are NOT MASKED, 0 for MASKED tokens.
- Token type ids – It is used in use cases like sequence classification or question answering. As these require two different sequences to be encoded in the same input IDs. Special tokens, such as the classifier\[CLS\] and separator\[SEP\] tokens are used to separate the sequences.



- we load the pretrained BERT tokenize with a cased vocabulary using BertTokenizer.from_pretrained(“bert-base-cased”).

- tokenizer.encode(text) tokenizes the input text and converts it into a sequence of token IDs.

- print(“Token IDs:”, encoding) prints the token IDs obtained after encoding.

- tokenizer.convert_ids_to_tokens(encoding) converts the token IDs back to their corresponding tokens.

- print(“Tokens:”, tokens) prints the tokens obtained after converting the token IDs

# Training the BERT model for Sentiment Analysis

Now we can fine-tuning process using the ‘Keras’ API ‘model.fit’.


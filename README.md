# SheniUni Privacy Policy Assistant (RAG)

[![Open In Colab](https://google.com)](https://colab.research.google.com/drive/1GChBQMUQflaoJDJReW3uwMe5pLBW1qny?usp=sharing)

Retrieval-Augmented Generation (RAG) assistant for the SheniUni (`sheniuni.ge`, last updated 2026) Privacy Policy & Terms of Use. Runs fully on open-source Hugging Face models with no external API key required, returning grounded answers alongside the matched policy section title and cosine similarity score.

## Try It in Google Colab

Run the notebook directly in your browser: [Open SheniUni Privacy Policy Assistant in Google Colab](https://colab.research.google.com/drive/1GChBQMUQflaoJDJReW3uwMe5pLBW1qny?usp=sharing).

1. Select a GPU runtime if available (the notebook uses `device = 0` when `torch.cuda.is_available()` is `True`, otherwise CPU `-1`).
2. Run the cells in order to install dependencies, load the embedding and generation models, launch the Gradio interface, and run the 9-question evaluation.

## How It Works

1. **Section chunking**: Stores the policy inline as 9 structured entries (`policy_chunks`: `notice` and `sec_1` through `sec_8`), each with an `id`, `title`, and `text`.
2. **Dense embeddings (`all-MiniLM-L6-v2`)**: Encodes all 9 policy sections into tensors with `SentenceTransformer("all-MiniLM-L6-v2")`.
3. **Top-1 retrieval (`util.cos_sim`)**: `find_best_section` embeds the user question, computes cosine similarity against all stored section embeddings, and picks `scores.argmax()`.
4. **Grounded generation (`Qwen/Qwen2.5-1.5B-Instruct`)**: `ask_privacy` passes only the top-matched section to a `transformers` `text-generation` pipeline (`max_new_tokens=60`, `do_sample=False`, `return_full_text=False`) with a system prompt restricting answers to the provided text.
5. **Web UI (`gradio`)**: Serves a `gr.Interface` with a question textbox and two output fields: `Answer` and `Source` (`Source: <title> (similarity: <score>)`).

## Tech Stack

- **Embeddings & Similarity**: `sentence-transformers` (`all-MiniLM-L6-v2`, `util.cos_sim`)
- **LLM Inference**: `transformers` + `torch` (`Qwen/Qwen2.5-1.5B-Instruct`)
- **Interface**: `gradio` (`gr.Interface`)

## Evaluation

Evaluated across 9 test questions (one per policy section, `top-1` retrieval):

| Metric | Score |
| :--- | :--- |
| Retrieval Hit@1 | 7/9 (77.8%) |
| Average Similarity | 0.568 |

- On the two missed top-1 lookups:
  - `"Why does SheniUni collect my exam inputs?"` (expected `sec_4`) matched `notice` (`0.623`), and the model reported insufficient context rather than guessing.
  - `"Can I ask to delete my personal data?"` (expected `sec_6`) matched `sec_8` (`0.617`), which still directed the user to email `olezazza@gmail.com` for data deletion requests.

## Notes & Limitations

- Only the single highest-scoring section (`argmax`) is passed to the LLM, so questions that span two sections (such as rights in `sec_6` and contact instructions in `sec_8`) only see one section at generation time.
- `max_new_tokens=60` keeps replies short and can truncate longer answers.

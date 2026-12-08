"""Terms page: what the project is, and what it does not promise."""
import streamlit as st

st.title("Terms of use")
st.caption("Last reviewed 8 December 2026 · plain statement, not a contract")

st.markdown(
    """
### What this is

Coursework for an Advanced AI course: an implementation of the three
Retrieval-Augmented Generation architectures described in the course deck -
Naive, Advanced and Modular - with a measured evaluation of how well
retrieval actually works. It is published so the work can be read and run,
not as a product.

### What it does not promise

**Answers can be wrong.** Retrieval can miss the passage that holds the
answer, and the repository measures how often: on the 25-question evaluation
set, the best configuration puts at least one relevant page in the top five
for 92% of questions. For the other 8% the answer is assembled from passages
that do not contain it.

**This is why every answer is quoted.** The passage each sentence came from
is shown beneath it, with the file and page. Read the sources before relying
on an answer - that is what they are there for.

**The system cannot say anything your documents do not contain.** It will
not fill a gap with outside knowledge, and when the retrieved passages do
not hold the answer it says so instead of inventing one. That is the point
of the architecture, not a limitation to work around.

**No warranty of any kind.** The software is provided as is. Do not use it
where a wrong answer has consequences - a medical, legal, financial or
safety decision.

### Your documents

You are responsible for what you add. Only add documents you are allowed to
read and process, and keep in mind that an unencrypted folder on a shared
computer is readable by anyone else using it.

### Third-party components

The project depends on work it does not own, each under its own licence:
Streamlit, NumPy, pypdf, python-docx and python-pptx; the MiniLM-L6-v2
embedding model and the ms-marco cross-encoder from the sentence-transformers
project. The research papers the demo corpus can download stay the property
of their authors and are fetched from arXiv rather than redistributed here.

### Reusing the code

The repository carries no licence file, so default copyright applies: the
source can be read and reviewed, but it is not released for reuse. Ask
first.
"""
)

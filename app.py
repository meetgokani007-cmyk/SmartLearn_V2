import streamlit as st
from sentence_transformers import SentenceTransformer

from smartlearn.engine import (
    MODEL_NAME,
    SmartLearnEngine,
    load_json,
    load_resources,
)
from smartlearn.evaluation import evaluate_queries


st.set_page_config(
    page_title="SmartLearn",
    page_icon="📚",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 900px; padding-top: 2rem; padding-bottom: 2rem;}
    h1, h2, h3 {color: #1f2937;}
    .small-note {color: #667085; font-size: 0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the search model and notes...")
def load_engine():
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    resources = load_resources("data/resources.csv")
    knowledge = load_json("data/knowledge_base.json")
    return SmartLearnEngine(resources, knowledge, model)


try:
    engine = load_engine()
except Exception as exc:
    st.error("SmartLearn couldn't load its search model or data files.")
    st.write("Check the deployment logs and make sure the model can be downloaded.")
    st.caption(f"Technical detail: {type(exc).__name__}: {exc}")
    st.stop()


st.title("SmartLearn")
st.caption("Find useful learning resources and get answers from a small set of study notes.")

with st.sidebar:
    st.subheader("About this app")
    st.write(
        "Search the notes and learning links included with this project. "
        "When I can't find a useful match, I'll say so instead of guessing."
    )
    st.divider()
    st.write("The answer section selects sentences from the notes and links to their sources. It does not ask a generative AI model to write new facts.")
    st.caption("Search runs inside this app. No paid API key is needed.")

tab_resources, tab_questions, tab_quality = st.tabs(
    ["Find resources", "Ask from the notes", "How it is tested"]
)

with tab_resources:
    st.subheader("Find a learning resource")
    query = st.text_input(
        "What are you trying to learn?",
        placeholder="For example: beginner machine learning with Python",
        key="resource_query",
    )
    col1, col2 = st.columns(2)
    with col1:
        level = st.selectbox("Your level", ["Any level", "Beginner", "Intermediate", "Advanced"])
    with col2:
        resource_type = st.selectbox("Resource type", ["Any type", "Documentation", "Course", "Tutorial", "Book"])

    if st.button("Search resources", type="primary", disabled=not query.strip()):
        matches = engine.recommend(query, level=level, resource_type=resource_type, top_k=5)
        if not matches:
            st.info("I couldn't find a close match. Try another phrase or remove one of the filters.")
        else:
            for number, item in enumerate(matches, start=1):
                with st.container(border=True):
                    st.markdown(f"**{number}. [{item['title']}]({item['url']})**")
                    st.caption(f"{item['type']} · {item['level']}")
                    st.write(item["description"])
                    st.caption("Topics: " + ", ".join(item["topics"]))

with tab_questions:
    st.subheader("Ask a question about the notes")
    st.write("Answers are selected from the notes below. Open the links to check the original material.")
    question = st.text_area(
        "Your question",
        placeholder="For example: What is cosine similarity used for?",
        height=95,
        key="question",
    )

    if st.button("Find an answer", type="primary", disabled=not question.strip()):
        result = engine.answer_from_evidence(question)

        if not result["supported"]:
            st.info(result["message"])
        else:
            st.markdown("**What the notes say**")
            for sentence in result["sentences"]:
                st.write("• " + sentence)

            st.markdown("**Sources**")
            for source in result["sources"]:
                st.markdown(f"- [{source['title']}]({source['url']})")

            st.caption(
                "These are selected passages, not a newly generated explanation. "
                "Check the linked source for full context."
            )

with tab_quality:
    st.subheader("How the search works")
    st.write(
        "SmartLearn combines two ways of finding information. Keyword search looks for shared terms. "
        "Semantic search compares sentence embeddings to find related meaning."
    )
    st.write(
        "FAISS stores the dense document vectors and finds nearby vectors. "
        "The two ranked lists are combined with Reciprocal Rank Fusion."
    )
    st.write(
        "A similarity score is not a probability that an answer is correct. "
        "The search threshold is an initial setting and should be checked against labelled test questions."
    )

    if st.button("Run the small retrieval test set"):
        evaluation_queries = load_json("data/evaluation_queries.json")
        report = evaluate_queries(engine, evaluation_queries, k=5)
        st.write("Results on the questions included with this project:")
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Precision@5", f"{report['mean_precision']:.2f}")
        c2.metric("Mean Recall@5", f"{report['mean_recall']:.2f}")
        c3.metric("MRR", f"{report['mrr']:.2f}")
        st.caption(
            "These scores only describe this small hand-labelled test set. "
            "They are not a guarantee of performance on every user's question."
        )
        st.dataframe(
            [
                {
                    "Question": row["query"],
                    "Precision@5": round(row["precision_at_k"], 2),
                    "Recall@5": round(row["recall_at_k"], 2),
                    "Reciprocal rank": round(row["reciprocal_rank"], 2),
                }
                for row in report["results"]
            ],
            use_container_width=True,
            hide_index=True,
        )

st.divider()
st.caption(
    "A student-built project for finding starting points while learning. "
    "The results depend on the notes and links included in the app."
)

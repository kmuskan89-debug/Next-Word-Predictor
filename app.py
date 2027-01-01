
import streamlit as st
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="NextWord AI | LSTM",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #172554 0%, transparent 35%),
        radial-gradient(circle at 90% 80%, #312e81 0%, transparent 30%),
        #080d1b;
    color: #f8fafc;
}

/* Main container */
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

/* Heading */
.hero {
    text-align: center;
    padding: 35px 10px 25px 10px;
}

.hero h1 {
    font-size: 55px;
    font-weight: 800;
    background: linear-gradient(90deg, #818cf8, #c084fc, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}

.hero p {
    color: #94a3b8;
    font-size: 17px;
}

/* Cards */
.custom-card {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 18px;
    padding: 24px;
    margin: 12px 0;
    backdrop-filter: blur(15px);
}

.card-heading {
    color: #a5b4fc;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 15px;
}

.generated-text {
    background: rgba(99, 102, 241, 0.12);
    border: 1px solid rgba(129, 140, 248, 0.4);
    padding: 22px;
    border-radius: 14px;
    font-size: 21px;
    line-height: 1.8;
    color: #e0e7ff;
    overflow-wrap: anywhere;
}

.highlight {
    color: #c4b5fd;
    font-weight: 800;
}

.info {
    color: #94a3b8;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(90deg, #6366f1, #9333ea);
    color: white;
    border: none;
    border-radius: 12px;
    height: 48px;
    font-weight: 700;
    transition: 0.3s;
}

div.stButton > button:hover {
    border: 1px solid #c4b5fd;
    transform: translateY(-2px);
}

textarea {
    border-radius: 12px !important;
}

#MainMenu, footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# LOAD MODEL AND FILES
# ---------------------------------

@st.cache_resource
def load_assets():

    model = tf.keras.models.load_model(
        "lstm_model.h5",
        compile=False
    )

    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    with open("max_len.pkl", "rb") as file:
        max_len = pickle.load(file)

    return model, tokenizer, max_len


try:
    model, tokenizer, max_len = load_assets()
    assets_loaded = True

except Exception as e:
    assets_loaded = False
    st.error(f"Error loading model files: {e}")


# ---------------------------------
# PREDICTION FUNCTION
# ---------------------------------

def predict_next_words(seed_text, num_words, temperature):

    generated_text = seed_text
    top_suggestions = []

    input_shape = model.input_shape

    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    model_input_length = input_shape[1]

    if model_input_length is None:
        model_input_length = max_len - 1

    for step in range(num_words):

        token_list = tokenizer.texts_to_sequences(
            [generated_text]
        )[0]

        token_list = pad_sequences(
            [token_list],
            maxlen=model_input_length,
            padding="pre"
        )

        predictions = model.predict(
            token_list,
            verbose=0
        )[0]

        # Temperature adjustment
        predictions = np.asarray(predictions, dtype=np.float64)

        predictions = np.maximum(predictions, 1e-10)

        predictions = np.log(predictions) / temperature

        predictions = np.exp(
            predictions - np.max(predictions)
        )

        probabilities = predictions / np.sum(predictions)

        # Get top 5 suggestions for first prediction
        if step == 0:

            top_indices = np.argsort(
                probabilities
            )[-5:][::-1]

            top_suggestions = [
                (
                    tokenizer.index_word.get(int(index), ""),
                    float(probabilities[index])
                )
                for index in top_indices
                if int(index) in tokenizer.index_word
            ]

        # Sample next word
        next_index = np.random.choice(
            len(probabilities),
            p=probabilities
        )

        next_word = tokenizer.index_word.get(
            int(next_index)
        )

        if next_word is None:
            break

        generated_text += " " + next_word

    return generated_text, top_suggestions


# ---------------------------------
# HEADER
# ---------------------------------

st.markdown("""
<div class="hero">

<h1>✨ NextWord AI</h1>

<p>
Intelligent Next Word Prediction powered by
Deep Learning & LSTM Neural Networks
</p>

</div>
""", unsafe_allow_html=True)


# ---------------------------------
# SIDEBAR
# ---------------------------------

with st.sidebar:

    st.markdown("## ⚙️ Settings")

    st.markdown("---")

    num_words = st.slider(
        "Words to generate",
        min_value=1,
        max_value=30,
        value=5
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.1,
        max_value=1.5,
        value=0.7,
        step=0.1
    )

    st.caption(
        "Lower temperature = more predictable output. "
        "Higher temperature = more varied output."
    )

    st.markdown("---")

    st.markdown("### 🧠 Model Information")

    st.markdown("""
    **Architecture:** LSTM

    **Task:** Next Word Prediction

    **Framework:** TensorFlow / Keras

    **Interface:** Streamlit
    """)

    st.markdown("---")

    st.markdown(
        "<p class='info'>Built with ❤️ using Deep Learning</p>",
        unsafe_allow_html=True
    )


# ---------------------------------
# MAIN INTERFACE
# ---------------------------------

if assets_loaded:

    col1, col2 = st.columns([1.5, 1])

    with col1:

        st.markdown("""
        <div class="custom-card">
        <div class="card-heading">✍️ Enter your starting text</div>
        <p class="info">
        Write a sentence and let the LSTM model
        predict what comes next.
        </p>
        </div>
        """, unsafe_allow_html=True)

        seed_text = st.text_area(
            "Starting text",
            placeholder="Once upon a time...",
            height=150,
            label_visibility="collapsed"
        )

        generate = st.button(
            "✨ Generate Next Words",
            use_container_width=True
        )

    with col2:

        st.markdown("""
        <div class="custom-card">

        <div class="card-heading">
        🚀 How it works
        </div>

        <p>01. Enter your starting sentence.</p>
        <p>02. Tokenizer converts words into numbers.</p>
        <p>03. LSTM processes the sequence.</p>
        <p>04. Model predicts the next word.</p>
        <p>05. Repeat to generate a sentence.</p>

        </div>
        """, unsafe_allow_html=True)

    # ---------------------------------
    # GENERATION
    # ---------------------------------

    if generate:

        if not seed_text.strip():

            st.warning("Please enter some starting text first.")

        elif not tokenizer.texts_to_sequences([seed_text])[0]:

            st.warning(
                "The model could not recognize any words "
                "from your input. Try another sentence."
            )

        else:

            with st.spinner("🧠 LSTM is generating your text..."):

                try:

                    result, suggestions = predict_next_words(
                        seed_text,
                        num_words,
                        temperature
                    )

                    st.session_state["result"] = result
                    st.session_state["suggestions"] = suggestions

                except Exception as e:

                    st.error(f"Prediction error: {e}")

    # ---------------------------------
    # DISPLAY RESULTS
    # ---------------------------------

    if "result" in st.session_state:

        st.markdown("---")

        st.markdown(
            "## 🎯 Generated Text"
        )

        st.markdown(
            f"""
            <div class="generated-text">
            {st.session_state["result"]}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("")

        st.markdown("### 🔮 Top Next Word Suggestions")

        suggestions = st.session_state["suggestions"]

        if suggestions:

            cols = st.columns(len(suggestions))

            for i, (word, probability) in enumerate(suggestions):

                with cols[i]:

                    st.metric(
                        label=f"Option {i+1}",
                        value=word,
                        delta=f"{probability*100:.2f}%"
                    )

        else:

            st.info("No suggestions available.")

        st.markdown("")

        if st.button("🔄 Clear & Start Again"):

            st.session_state.pop("result", None)
            st.session_state.pop("suggestions", None)

            st.rerun()

else:

    st.info(
        "Place model.h5, tokenizer.pkl and max_len.pkl "
        "in the project directory to start the application."
    )


# ---------------------------------
# FOOTER
# ---------------------------------

st.markdown("---")

st.markdown(
    """
    <p style="text-align:center; color:#64748b; font-size:13px;">
    NextWord AI · Powered by LSTM Deep Learning
    </p>
    """,
    unsafe_allow_html=True
)

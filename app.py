import streamlit as st
from textblob import TextBlob
from llama_cpp import Llama
import json
import datetime

# ---------------- Model Loader ----------------
@st.cache_resource
def load_model():
    return Llama(model_path="D:\\LLM\\model\\mistral.gguf", n_ctx=2048, n_gpu_layers=20)

llm = load_model()

# ---------------- Sentiment Function ----------------
def get_sentiment(text):
    text_lower = text.lower()

    negative_indicators = [
        'low', 'sad', 'depressed', 'anxious', 'stress', 'tough', 'hard',
        'struggle', 'bad', 'down', 'upset', 'unhappy', 'miserable', 'hopeless',
        'alone', 'lonely', 'tired', 'exhausted', 'overwhelmed', 'frustrated'
    ]
    positive_indicators = [
        'happy', 'good', 'great', 'excited', 'joy', 'love', 'awesome',
        'fantastic', 'wonderful', 'amazing', 'better', 'improved', 'glad'
    ]

    if any(word in text_lower for word in negative_indicators):
        return "😔 Negative"
    if any(word in text_lower for word in positive_indicators):
        return "😊 Positive"

    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.2:
        return "😊 Positive"
    elif polarity < -0.2:
        return "😔 Negative"
    else:
        return "😐 Neutral"

# ---------------- Sidebar with Theme Toggle ----------------
with st.sidebar:
    st.title("⚙️ Settings")
    dark_mode = st.toggle("🌙 Dark Mode", value=True)

    st.divider()
    st.title("📤 Export")
    if "history" in st.session_state and st.session_state.history:
        # Export as JSON
        chat_json = json.dumps(
            [{"role": r, "message": m, "sentiment": s} for r, m, s in st.session_state.history],
            indent=2, ensure_ascii=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Export Chat (JSON)",
            data=chat_json,
            file_name=f"chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )

        # Export as TXT
        chat_txt = "\n".join(
            f"{r}: {m} {f'[{s}]' if s else ''}" for r, m, s in st.session_state.history
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Export Chat (TXT)",
            data=chat_txt,
            file_name=f"chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
        )

    st.divider()
    st.title("ℹ️ About")
    st.info("""
    This chatbot combines:
    - Mistral AI for intelligent responses  
    - Sentiment analysis for emotional understanding  
    - Dark/Light theme toggle  
    - Export chat as JSON or TXT  
    """)

    st.divider()
    st.subheader("🎭 Sentiment Guide")
    st.markdown("""
    - 😊 Positive: Happy, excited, content  
    - 😔 Negative: Sad, stressed, anxious  
    - 😐 Neutral: Mixed or balanced emotions
    """)

    if st.button("🗑️ Clear Chat", type="secondary"):
        st.session_state.history = []
        st.rerun()

# ---------------- Theme CSS ----------------
if dark_mode:
    st.markdown("""
    <style>
        body { background-color: #0e1117; }
        .main-header {
            text-align: center;
            padding: 1.5rem;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 20px;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 20px rgba(0,0,0,0.35);
        }
        .user-message {
            background: rgba(100, 181, 246, 0.9);
            padding: 1rem;
            border-radius: 20px 20px 0 20px;
            margin: 0.7rem 0;
            color: #0d47a1;
            box-shadow: 0 3px 6px rgba(0,0,0,0.2);
        }
        .bot-message {
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(8px);
            padding: 1rem;
            border-radius: 20px 20px 20px 0;
            margin: 0.7rem 0;
            color: #f5f5f5;
            border: 1px solid #444;
            box-shadow: 0 3px 6px rgba(0,0,0,0.3);
        }
        .sentiment-badge {
            font-size: 0.85em;
            padding: 0.35rem 0.8rem;
            border-radius: 12px;
            margin-top: 0.35rem;
            display: inline-block;
            font-weight: 600;
        }
        .positive { background-color: #2e7d32; color: #e8f5e9; }
        .negative { background-color: #c62828; color: #ffebee; }
        .neutral  { background-color: #555; color: #eee; }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
        body { background-color: #fafafa; }
        .main-header {
            text-align: center;
            padding: 1.5rem;
            background: linear-gradient(135deg, #42a5f5 0%, #5c6bc0 100%);
            color: white;
            border-radius: 20px;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 20px rgba(0,0,0,0.25);
        }
        .user-message {
            background: #e3f2fd;
            padding: 1rem;
            border-radius: 20px 20px 0 20px;
            margin: 0.7rem 0;
            color: #0d47a1;
            box-shadow: 0 3px 6px rgba(0,0,0,0.15);
        }
        .bot-message {
            background: #ffffff;
            padding: 1rem;
            border-radius: 20px 20px 20px 0;
            margin: 0.7rem 0;
            color: #212121;
            border: 1px solid #ddd;
            box-shadow: 0 3px 6px rgba(0,0,0,0.15);
        }
        .sentiment-badge {
            font-size: 0.85em;
            padding: 0.35rem 0.8rem;
            border-radius: 12px;
            margin-top: 0.35rem;
            display: inline-block;
            font-weight: 600;
        }
        .positive { background-color: #e8f5e9; color: #2e7d32; }
        .negative { background-color: #ffebee; color: #c62828; }
        .neutral  { background-color: #eeeeee; color: #424242; }
    </style>
    """, unsafe_allow_html=True)

# ---------------- Header ----------------
st.markdown("""
<div class="main-header">
    <h1>🤖 Mistral AI Assistant</h1>
    <p style="opacity:0.85;">Powered by Mistral + Sentiment Analysis</p>
</div>
""", unsafe_allow_html=True)

# ---------------- Chat History ----------------
if "history" not in st.session_state:
    st.session_state.history = []

for role, message, sentiment in st.session_state.history:
    if role == "You":
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f'<div class="user-message">{message}</div>', unsafe_allow_html=True)
        with col2:
            if sentiment == "😊 Positive":
                st.markdown(f'<div class="sentiment-badge positive">{sentiment}</div>', unsafe_allow_html=True)
            elif sentiment == "😔 Negative":
                st.markdown(f'<div class="sentiment-badge negative">{sentiment}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="sentiment-badge neutral">{sentiment}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-message">{message}</div>', unsafe_allow_html=True)

# ---------------- Chat Input ----------------
user_input = st.chat_input("💬 Type your message here...")

if user_input:
    with st.spinner("🤔 Thinking..."):
        sentiment = get_sentiment(user_input)
        prompt = f"[INST] {user_input} [/INST]"
        response = llm(prompt, max_tokens=200, stop=["</s>"])["choices"][0]["text"].strip()

        st.session_state.history.append(("You", user_input, sentiment))
        st.session_state.history.append(("Bot", response, None))
        
        st.rerun()

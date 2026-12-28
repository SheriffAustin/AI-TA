import sqlite3

import requests
import streamlit as st
import tutor

st.set_page_config(page_title="AI CUP TA", page_icon="☀️")
st.title("AI CUP TA")
history = st.session_state.setdefault("history", [])


def reset():
    st.session_state.history = []
    st.session_state.idea = ""
    st.session_state.question = ""


with st.sidebar:
    stage = st.selectbox("Competition Stage", tutor.STAGES, disabled=bool(history))
    model = st.selectbox("Ollama Model", ["qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:3b"])
    rag = st.toggle("RAG ON / OFF", value=True)
    k = st.slider("Retriever Top-k", 1, 5, 2)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.1)
    cpu = st.checkbox("Use CPU", value=True)
    prompt = st.text_area("System Prompt", tutor.PROMPT, height=155)
    st.link_button("AIdea Competition Rules", "https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699")

if st.session_state.pop("clear_idea", False):
    st.session_state.idea = ""
idea = st.text_input("My idea or what I have tried", key="idea")
question = st.text_area("My question", key="question", placeholder="How are localization and root cause descriptions weighted in the final score?")
ask_col, hint_col, new_col = st.columns(3)
ask = ask_col.button("Ask AI Tutor", type="primary")
more = hint_col.button("More Hints", disabled=not history or history[-1]["tier"] >= 3)
new_col.button("New Question", on_click=reset)
if ask or more:
    settings = dict(model=model, rag=rag, k=k, temperature=temperature, cpu=cpu, prompt=prompt)
    try:
        with st.spinner("Qwen is preparing a hint..."):
            row = tutor.answer(history, stage, idea, question, more, settings)
        history.append(row)
        st.session_state.clear_idea = True
        st.rerun()
    except FileNotFoundError:
        st.error("Place course_notes.txt in the same folder as app.py.")
    except requests.RequestException as exc:
        st.error(f"Could not get a response. Check that Ollama is running and {model} is installed. {exc}")
    except (ValueError, KeyError, sqlite3.Error) as exc:
        st.error(str(exc))

with st.sidebar:
    st.download_button("Download Conversation Log", tutor.export().encode(), "turns.jsonl", "application/jsonl")
if history:
    st.caption("Saved automatically. Enter your updated idea above to request the next hint.")
for row in reversed(history):
    st.subheader(f"{row['stage']} · Hint Level {row['tier']}")
    st.caption(row["idea"] + " / " + row["question"])
    st.markdown(row["reply"], unsafe_allow_html=False)
    st.caption(f"{row['model']} · {row['seconds']} seconds · RAG {'ON' if row['rag'] else 'OFF'}")
    if row.get("guided"):
        st.caption("Rule-based hint from the retrieved scoring formula.")
    elif row["fallback"]:
        st.info("Both replies failed the output check. Showing a fallback hint.")
    elif row["retry"]:
        st.caption("The first reply failed the output check. Qwen generated a new hint.")
    if row["rag"] and not row["refs"]:
        st.warning("No matching passages were found for this question.")
    for i, body, score in row["refs"]:
        with st.expander(f"Course Passage {i} | Cosine Similarity {score:.3f}"):
            st.write(body)
    st.divider()


import streamlit as st
import time
import torch
from eval.inference import InferenceEngine
from data.synthetic import SyntheticDataGenerator, NeedleConfig
import numpy as np

st.set_page_config(page_title="Beacon Memory Demo", layout="wide")

@st.cache_resource
def load_engine():
    return InferenceEngine()

engine = load_engine()

st.title("🔦 Beacon Memory: Tiny Transformer Demo")
st.markdown("""
This demo showcases a **Tiny Transformer** utilizing **Beacon Memory** to solve long-context retrieval tasks efficiently.
""")

# Sidebar settings
st.sidebar.header("Configuration")
memory_mode = st.sidebar.selectbox(
    "Memory Mode",
    ["full_context", "sliding_window", "beacon_memory"],
    index=2
)

context_length = st.sidebar.slider("Context Length (Tokens)", 128, 2048, 512, step=128)
needle_depth = st.sidebar.slider("Needle Depth (%)", 0.0, 1.0, 0.5)

# Tabs
tab1, tab2 = st.tabs(["Needle Test (Retrieval)", "Free Generation"])

with tab1:
    st.header("Needle in a Haystack Test")
    st.write("We will hide a secret passkey in a long document and ask the model to retrieve it.")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Run Test"):
            with st.spinner("Generating data and running inference..."):
                # Generate Needle Data
                vocab_size = engine.vocab_size
                needle_val = np.random.randint(100, 9999) # 4 digit number
                
                # Use engine's tokenizer to ensure we encode prompts correctly
                # We construct the prompt manually string-wise to match strict generation
                needle_str = f"The special pass code is {needle_val}."
                padding_len = context_length - 20 # crude approx
                
                # Make a visual representation
                prompt_text = f"[START] ... {padding_len // 2} garbage characters ... \n\n**{needle_str}**\n\n... {padding_len // 2} garbage characters ... [END]\n\n"
                prompt_text += "Question: What is the special pass code?\nAnswer:"
                
                st.info(f"Prompt Structure:\n{prompt_text}")
                
                # Actually run it using the engine's internal generator logic?
                # Or just construct a long string.
                # Constructing string is safer for "Chat" interface feel.
                
                # Make garbage
                garbage = " ".join(["word" for _ in range(padding_len // 5)])
                
                # Insert needle
                split = int(len(garbage) * needle_depth)
                full_prompt = garbage[:split] + " " + needle_str + " " + garbage[split:] + " Question: What is the special pass code? Answer:"
                
                # Measure
                start = time.time()
                result_text = engine.generate(full_prompt, max_new_tokens=10, mode=memory_mode)
                end = time.time()
                
                st.success(f"Generated: **{result_text}**")
                
                # Check
                if str(needle_val) in result_text:
                    st.balloons()
                    st.markdown("### ✅ Correct Retrieval!")
                else:
                    st.error(f"❌ Failed. Expected {needle_val}")
                
                st.caption(f"Latency: {(end-start)*1000:.2f} ms")


with tab2:
    st.header("Playground")
    user_input = st.text_area("Enter a prompt:", height=200, value="Once upon a time in a land far away,")
    
    if st.button("Generate"):
        with st.spinner("Thinking..."):
            res = engine.generate(user_input, max_new_tokens=50, mode=memory_mode)
            st.write(res)

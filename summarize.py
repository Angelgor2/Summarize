from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Load the model and tokenizer directly
model_name = "facebook/bart-large-cnn"
print("Loading model... this may take a moment.")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
print("Model loaded successfully.")

def summarize_text(text):
    # 2. Prepare the text
    inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
    
    # 3. Generate the summary
    summary_ids = model.generate(
        inputs["input_ids"], 
        num_beams=2, 
        min_length=30, 
        max_length=130, 
        early_stopping=True
    )
    
    # 4. Decode the output back to text
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# 5. Your article text
article = """
AI may enable achieving educational priorities in better ways, at scale, and with lower costs.
Addressing varied unfinished learning of students due to the pandemic is a policy priority, and
AI may improve the adaptivity of learning resources to students’ strengths and needs. Improving
teaching jobs is a priority, and via automated assistants or other tools, AI may provide teachers
greater support. AI may also enable teachers to extend the support they offer to individual
students when they run out of time. Developing resources that are responsive to the knowledge
and experiences students bring to their learning—their community and cultural assets—is a
priority, and AI may enable greater customizability of curricular resources to meet local needs.As seen in voice assistants, mapping tools, shopping recommendations, essay-writing capabilities,
and other familiar applications, AI may enhance educational services.

"""

# 6. Run it
print("Summary:", summarize_text(article))




    
   
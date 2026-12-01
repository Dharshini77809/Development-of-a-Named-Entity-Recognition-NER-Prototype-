### Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework
## Date: 01-12-2026
### AIM:
   To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:
Named Entity Recognition (NER) is an important Natural Language Processing (NLP) task used to identify and classify entities such as person names, organizations, locations, dates, and other important information from unstructured text. Manual extraction of these entities from large amounts of textual data is time-consuming and inefficient. Therefore, there is a need to develop an intelligent automated system that can accurately recognize and categorize entities from user-provided text.

The objective of this project is to design and develop a Named Entity Recognition (NER) prototype application using a fine-tuned BART/BERT model integrated with the Gradio framework. The application should allow users to input text through a simple web interface and obtain highlighted named entities as output in real time.

### DESIGN STEPS:
STEP 1:
Install and import the required libraries such as transformers, torch, and gradio for building the NLP application.

STEP 2:
Load the pre-trained/fine-tuned NER model using the Hugging Face Transformers pipeline for performing Named Entity Recognition tasks.

STEP 3:
Define a Python function that accepts user input text, processes it through the NER pipeline, and returns the detected entities with their labels.

STEP 4:
Create a Gradio user interface that allows users to enter text and visualize the extracted named entities interactively.

STEP 5:
Launch the Gradio application locally or on a web interface for testing and demonstration purposes.

## PROGRAM
 ## Name: Priyadharshini S
 ## Register number: 212225230218
```
import os
import io
from IPython.display import Image, display, HTML
from PIL import Image
import base64
from dotenv import load_dotenv, find_dotenv

_ = load_dotenv(find_dotenv())

hf_api_key = os.environ['HF_API_KEY']

import requests
import json
import gradio as gr


def get_completion(inputs, parameters=None, ENDPOINT_URL=os.environ['HF_API_NER_BASE']):
    headers = {
        "Authorization": f"Bearer {hf_api_key}",
        "Content-Type": "application/json"
    }

    data = {"inputs": inputs}

    if parameters is not None:
        data.update({"parameters": parameters})

    response = requests.request(
        "POST",
        ENDPOINT_URL,
        headers=headers,
        data=json.dumps(data)
    )

    return response.json()


API_URL = os.environ['HF_API_NER_BASE']


def merge_tokens(tokens):
    merged_tokens = []

    for token in tokens:
        if merged_tokens and token['entity'].startswith('I-') and merged_tokens[-1]['entity'].endswith(token['entity'][2:]):
            last_token = merged_tokens[-1]
            last_token['word'] += token['word'].replace('##', '')
            last_token['end'] = token['end']
            last_token['score'] = (last_token['score'] + token['score']) / 2
        else:
            merged_tokens.append(token)

    return merged_tokens


def ner(input):
    output = get_completion(
        input,
        parameters=None,
        ENDPOINT_URL=API_URL
    )

    merged_tokens = merge_tokens(output)

    return {
        "text": input,
        "entities": merged_tokens
    }


gr.close_all()

demo = gr.Interface(
    fn=ner,
    inputs=[
        gr.Textbox(
            label="Text to find entities",
            lines=2
        )
    ],
    outputs=[
        gr.HighlightedText(
            label="Text with entities"
        )
    ],
    title="NER with dslim/bert-base-NER",
    description="Find entities using the dslim/bert-base-NER model under the hood!",
    allow_flagging="never",
    examples=[
        "My name is Andrew and I live in California",
        "My name is Priyadharshini and I work at HuggingFace"
    ]
)

demo.launch(server_port=int(os.environ.get('PORT3', 7860)))
```
### OUTPUT
<img width="1816" height="866" alt="Modern NER Entity Detection Dashboard" src="https://github.com/user-attachments/assets/8d084408-312a-4c8e-b8cf-da8faa1d676c" />


## RESULT
The Named Entity Recognition (NER) prototype was successfully developed using a fine-tuned BART model and the Gradio framework. The system identifies and extracts important entities such as Person (PER), Organization (ORG), Location (LOC), and Miscellaneous (MISC) from the given text. The Gradio interface allows users to enter text and view the detected entities with different color highlights. Thus, the prototype provides a simple and user-friendly approach to automatic Named Entity Recognition.

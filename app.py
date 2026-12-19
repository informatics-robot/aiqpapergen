"""
International PakAngels Institute of AI
AI Question Paper Generator

One codebase, two interfaces:
  Colab / Gradio:  !python app.py --gradio
  Streamlit:       streamlit run app.py

Configure GROQ_API_KEY (and optionally GROQ_MODEL) in your environment
or Streamlit secrets.
"""

import os
import sys
import base64
import json
import re
import tempfile
from pathlib import Path
from typing import Optional

import gradio as gr
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader
from docx import Document as DocxDocument
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether
)
from xml.sax.saxutils import escape


INSTITUTE = "International PakAngels Institute of AI"
ADDRESS = "Islamabad, Pakistan"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# Embedded vector logo: a small neural-network / AI-inspired emblem.
LOGO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="150" height="150" viewBox="0 0 150 150">
 <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
 <stop offset="0" stop-color="#18a6a6"/><stop offset="1" stop-color="#3156a6"/></linearGradient></defs>
 <circle cx="75" cy="75" r="68" fill="#eef7ff" stroke="url(#g)" stroke-width="7"/>
 <path d="M48 105V48l27-15 27 15v57M48 67h54M48 86h54" fill="none" stroke="url(#g)" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>

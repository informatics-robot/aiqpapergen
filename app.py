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

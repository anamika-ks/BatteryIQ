import html
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# =========================================================
# 1. CONFIGURATION & CONSTANTS
# =========================================================

DEFAULT_MODEL_PATH = Path(r"D:\IHUB\ML\battery_life\battery_life.joblib")
DEFAULT_ENCODER_PATH = Path(r"D:\IHUB\ML\battery_life\network_encoder.joblib")

MODEL_PATH = Path(os.getenv("BATTERY_MODEL_PATH", DEFAULT_MODEL_PATH))
ENCODER_PATH = Path(os.getenv("BATTERY_ENCODER_PATH", DEFAULT_ENCODER_PATH))

SUMMARY_KEYS = [
    "Battery capacity",
    "Battery age",
    "Charge cycles",
    "Device temperature",
    "Screen brightness",
    "Screen time",
    "Gaming duration",
    "Network profile",
    "Background apps",
    "Power saving",
]

PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "Light Daily": {
        "battery_capacity": 5000,
        "battery_age": 6,
        "charge_cycles": 220,
        "phone_temp": 34.5,
        "screen_brightness": 40,
        "screen_time": 3.0,
        "gaming_hours": 0.0,
        "apps_open": 6,
        "network_hint": "wifi",
        "power_saving_mode": False,
    },
    "Heavy Gamer": {
        "battery_capacity": 4500,
        "battery_age": 18,
        "charge_cycles": 780,
        "phone_temp": 43.2,
        "screen_brightness": 85,
        "screen_time": 8.5,
        "gaming_hours": 4.0,
        "apps_open": 24,
        "network_hint": "5g",
        "power_saving_mode": False,
    },
    "Battery Saver": {
        "battery_capacity": 5000,
        "battery_age": 12,
        "charge_cycles": 350,
        "phone_temp": 33.8,
        "screen_brightness": 30,
        "screen_time": 4.0,
        "gaming_hours": 0.2,
        "apps_open": 5,
        "network_hint": "lte",
        "power_saving_mode": True,
    },
}

BATTERY_ICON_SVG = """
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor"
     stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <rect x="2" y="7" width="18" height="10" rx="2" ry="2"></rect>
    <line x1="22" y1="11" x2="22" y2="13"></line>
    <line x1="6" y1="11" x2="6" y2="13"></line>
    <line x1="10" y1="11" x2="10" y2="13"></line>
</svg>
"""

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700;800&display=swap');

:root {
    --page-bg: #050507;
    --surface: #111318;
    --surface-muted: #0a0c10;
    --ink-primary: #f8fafc;
    --ink-secondary: #94a3b8;
    --ink-muted: #64748b;
    --border-light: rgba(255, 255, 255, 0.09);
    --border-strong: rgba(255, 255, 255, 0.16);
    --border-accent: rgba(59, 130, 246, 0.42);
    --accent: #2563eb;
    --accent-soft: rgba(37, 99, 235, 0.12);
    --good: #4ade80;
    --warn: #fbbf24;
    --bad: #f87171;
    --spring: cubic-bezier(0.32, 0.72, 0, 1);
    --smooth: cubic-bezier(0.22, 1, 0.36, 1);
}

*, *::before, *::after {
    box-sizing: border-box;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    min-height: 100vh;
    width: 100%;
    background:
        radial-gradient(ellipse 65% 42% at 15% 5%, rgba(37, 99, 235, 0.16), transparent 60%),
        radial-gradient(ellipse 55% 45% at 88% 92%, rgba(56, 189, 248, 0.07), transparent 60%),
        linear-gradient(165deg, #040507 0%, #0b0d12 52%, #13161e 100%);
    color: var(--ink-primary);
    overflow-x: hidden;
}

.block-container {
    max-width: 1440px !important;
    width: 100% !important;
    padding: 1.1rem 2.2rem 1.5rem 2.2rem !important;
}

header[data-testid="stHeader"],
#MainMenu,
footer,
div[data-testid="stToolbar"],
div[data-testid="stIFrame"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}

/* Identical width and height across both left and right columns */
div[data-testid="stHorizontalBlock"] {
    display: flex !important;
    align-items: stretch !important;
}

div[data-testid="stColumn"] {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    display: flex !important;
    flex-direction: column !important;
}

div[data-testid="stColumn"] > div,
div[data-testid="stColumn"] > div > div[data-testid="stVerticalBlock"],
div[data-testid="stColumn"] > div > div[data-testid="stVerticalBlock"] > div[data-testid="stMarkdown"],
div[data-testid="stColumn"] > div > div[data-testid="stVerticalBlock"] > div[data-testid="stMarkdown"] > div[data-testid="stMarkdownContainer"] {
    flex: 1 1 auto !important;
    width: 100% !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
}

/* Header Bar */
.top-shell {
    position: relative;
    background:
        radial-gradient(circle at 4% 50%, rgba(37, 99, 235, 0.22), transparent 42%),
        linear-gradient(95deg, rgba(15, 18, 26, 0.96) 0%, rgba(20, 24, 35, 0.96) 55%, rgba(15, 18, 26, 0.96) 100%);
    backdrop-filter: blur(14px);
    border: 1px solid var(--border-strong);
    border-radius: 18px;
    min-height: 76px;
    padding: 14px 26px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    margin-bottom: 36px;
    box-shadow:
        0 14px 32px -12px rgba(0, 0, 0, 0.85),
        inset 0 1px 0 rgba(255, 255, 255, 0.08);
    animation: headerEnter 0.55s var(--spring) both;
}

.brand-cluster {
    display: flex;
    align-items: center;
    gap: 15px;
    min-width: 0;
}

.brand-badge {
    width: 48px;
    height: 48px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.22) 0%, rgba(37, 99, 235, 0.28) 55%, rgba(15, 23, 42, 0.95) 100%);
    border: 1px solid rgba(125, 211, 252, 0.38);
    color: #bae6fd;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.25);
    transition: transform 0.35s var(--spring), border-color 0.25s var(--smooth);
}

.brand-cluster:hover .brand-badge {
    transform: scale(1.05);
    border-color: rgba(186, 230, 253, 0.7);
}

.brand-text-col {
    display: flex;
    flex-direction: column;
    min-width: 0;
}

.brand-name {
    font-size: 23px;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--ink-primary);
    line-height: 1.15;
}

/* BatteryIQ tagline below the header */
.header-tagline {
    text-align: center;
    color: #a8b6ca;
    font-size: 30px;
    font-weight: 500;
    letter-spacing: 0.015em;
    line-height: 1.6;
    margin: -20px 0 28px 0;
}

.header-tagline span {
    color: #7dd3fc;
    font-weight: 700;
}

.brand-desc {
    font-size: 13px;
    color: var(--ink-secondary);
    margin-top: 3px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.header-right {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-shrink: 0;
}

.header-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: #93c5fd;
    padding: 6px 10px;
    border-radius: 999px;
    background: rgba(37, 99, 235, 0.12);
    border: 1px solid rgba(96, 165, 250, 0.25);
}

/* Right Card (Enter Device Details) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    flex: 1 1 auto !important;
    width: 100% !important;
    min-height: 620px !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    background: linear-gradient(180deg, rgba(18, 21, 28, 0.96) 0%, rgba(11, 13, 18, 0.98) 100%) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 18px !important;
    padding: 20px 24px !important;
    box-shadow: 0 14px 34px -14px rgba(0, 0, 0, 0.82) !important;
    animation: motionEnter 0.62s var(--spring) 0.06s both;
    transition: border-color 0.25s var(--smooth), box-shadow 0.3s var(--spring) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--border-strong) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] > div {
    flex: 1 1 auto !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
}

div[data-testid="stForm"] {
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
}

.card-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    padding-bottom: 12px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border-light);
}

.card-title {
    font-size: 16px;
    font-weight: 800;
    color: var(--ink-primary);
    letter-spacing: -0.01em;
}

.card-subtitle {
    font-size: 12px;
    color: var(--ink-secondary);
    margin-top: 2px;
}

.preset-strip-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 7px;
}

.preset-strip-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-secondary);
}

.preset-selected-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 700;
    color: #7dd3fc;
}

/* Preset buttons: locked in place, zero downward shift */
div[data-testid="stButton"] button,
div[data-testid="stButton"] button:hover,
div[data-testid="stButton"] button:active,
div[data-testid="stButton"] button:focus,
div[data-testid="stButton"] button:focus-visible {
    position: static !important;
    top: auto !important;
    transform: none !important;
    translate: none !important;
    margin: 0 !important;
    animation: none !important;
    transition: background-color 0.12s ease, color 0.12s ease, border-color 0.12s ease !important;
    width: 100%;
    min-height: 36px !important;
    height: 36px !important;
    border-radius: 999px !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    padding: 0 14px !important;
}

div[data-testid="stButton"] button[kind="secondary"] {
    background: rgba(16, 20, 29, 0.9) !important;
    color: var(--ink-secondary) !important;
    border: 1px solid var(--border-light) !important;
}

div[data-testid="stButton"] button[kind="secondary"]:hover {
    color: var(--ink-primary) !important;
    border-color: rgba(96, 165, 250, 0.45) !important;
    background: rgba(37, 99, 235, 0.14) !important;
}

/* Bright highlight when selected */
div[data-testid="stButton"] button[kind="primary"],
div[data-testid="stButton"] button[kind="primary"]:hover,
div[data-testid="stButton"] button[kind="primary"]:active,
div[data-testid="stButton"] button[kind="primary"]:focus {
    background: linear-gradient(135deg, #38bdf8 0%, #2563eb 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border: 1px solid #e0f2fe !important;
    box-shadow: 0 0 20px rgba(56, 189, 248, 0.55) !important;
}

button.bq-preset-active,
button.bq-preset-active:hover,
button.bq-preset-active:active,
button.bq-preset-active:focus {
    position: static !important;
    top: auto !important;
    transform: none !important;
    translate: none !important;
    background: linear-gradient(135deg, #38bdf8 0%, #2563eb 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border: 1px solid #e0f2fe !important;
    box-shadow: 0 0 20px rgba(56, 189, 248, 0.55) !important;
}

.section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #93c5fd;
    margin: 14px 0 8px 0;
    display: flex;
    align-items: center;
    gap: 8px;
}

.section-label::after {
    content: "";
    flex: 1;
    height: 1px;
    background: rgba(255, 255, 255, 0.06);
}

/* Form Controls */
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    color: var(--ink-secondary) !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

div[data-testid="stNumberInput"] input {
    background: var(--surface-muted) !important;
    color: var(--ink-primary) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 10px !important;
    min-height: 40px !important;
    height: 40px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
    transition: border-color 0.2s var(--smooth), box-shadow 0.25s var(--spring), background 0.2s var(--smooth) !important;
}

div[data-testid="stNumberInput"] input:focus {
    background: #0e1117 !important;
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.22) !important;
}

div[data-testid="stNumberInput"] button {
    background: #141821 !important;
    color: var(--ink-secondary) !important;
    border: none !important;
    height: 40px !important;
    width: 28px !important;
    transition: background 0.18s var(--smooth), color 0.18s var(--smooth) !important;
}

div[data-testid="stNumberInput"] button:hover {
    background: #1f2534 !important;
    color: var(--ink-primary) !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: var(--surface-muted) !important;
    color: var(--ink-primary) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 10px !important;
    min-height: 40px !important;
    height: 40px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
    transition: border-color 0.2s var(--smooth), box-shadow 0.25s var(--spring) !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover {
    border-color: var(--border-strong) !important;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] span {
    color: var(--ink-primary) !important;
    line-height: 38px !important;
}

div[data-testid="stCheckbox"] {
    background: var(--surface-muted);
    border: 1px solid var(--border-light);
    border-radius: 11px;
    padding: 10px 14px;
    margin-top: 10px;
    transition: border-color 0.2s var(--smooth), background 0.2s var(--smooth);
}

div[data-testid="stCheckbox"]:hover {
    border-color: var(--border-strong);
    background: #0d1016;
}

div[data-testid="stCheckbox"] label {
    color: var(--ink-primary) !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
}

/* Centered Predict Button below Power Saving */
.stFormSubmitButton {
    margin-top: 20px !important;
    display: flex !important;
    justify-content: center !important;
}

.stFormSubmitButton button {
    position: relative;
    overflow: hidden;
    width: auto !important;
    min-width: 240px !important;
    padding: 0 30px !important;
    min-height: 46px !important;
    height: 46px !important;
    background: linear-gradient(135deg, #38bdf8 0%, #2563eb 50%, #4f46e5 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(224, 242, 254, 0.42) !important;
    border-radius: 999px !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-size: 13.5px !important;
    font-weight: 700 !important;
    letter-spacing: 0.015em !important;
    box-shadow:
        0 10px 26px -6px rgba(37, 99, 235, 0.72),
        0 0 18px rgba(56, 189, 248, 0.16),
        inset 0 1px 0 rgba(255, 255, 255, 0.35) !important;
    transition:
        transform 0.3s var(--spring),
        box-shadow 0.3s var(--spring),
        border-color 0.22s var(--smooth),
        filter 0.22s var(--smooth) !important;
}

.stFormSubmitButton button::before {
    content: "";
    position: absolute;
    top: 0;
    left: -130%;
    width: 70%;
    height: 100%;
    background: linear-gradient(
        90deg,
        transparent 0%,
        rgba(255, 255, 255, 0.32) 50%,
        transparent 100%
    );
    transform: skewX(-24deg);
    transition: left 0.65s var(--spring);
    pointer-events: none;
}

.stFormSubmitButton button:hover {
    transform: translateY(-2px) scale(1.015);
    filter: brightness(1.08);
    border-color: rgba(240, 249, 255, 0.72) !important;
    box-shadow:
        0 16px 34px -6px rgba(59, 130, 246, 0.86),
        0 0 24px rgba(56, 189, 248, 0.3),
        inset 0 1px 0 rgba(255, 255, 255, 0.45) !important;
}

.stFormSubmitButton button:hover::before {
    left: 160%;
}

.stFormSubmitButton button:active {
    transform: translateY(0px) scale(0.98);
}

.stFormSubmitButton button:focus-visible {
    outline: none !important;
    box-shadow:
        0 14px 28px -6px rgba(59, 130, 246, 0.85),
        0 0 0 3px rgba(125, 211, 252, 0.5) !important;
}

/* Left Prediction Panel */
.result-card {
    flex: 1 1 auto;
    width: 100%;
    min-height: 620px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: linear-gradient(180deg, rgba(18, 21, 28, 0.96) 0%, rgba(11, 13, 18, 0.98) 100%);
    border: 1px solid var(--border-light);
    border-radius: 18px;
    padding: 20px 24px;
    box-shadow: 0 14px 34px -14px rgba(0, 0, 0, 0.82);
    animation: motionEnter 0.65s var(--spring) 0.05s both;
}

.result-card:hover {
    border-color: var(--border-strong);
}

.prediction-hero {
    background:
        radial-gradient(circle at 92% 15%, rgba(56, 189, 248, 0.14), transparent 50%),
        linear-gradient(135deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid var(--border-accent);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 14px;
    animation: springPop 0.5s var(--spring) both;
}

.prediction-top-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
}

.prediction-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #93c5fd;
}

.tier-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    letter-spacing: 0.03em;
}

.tier-high {
    color: var(--good);
    background: rgba(74, 222, 128, 0.12);
    border: 1px solid rgba(74, 222, 128, 0.28);
}

.tier-mid {
    color: var(--warn);
    background: rgba(251, 191, 36, 0.12);
    border: 1px solid rgba(251, 191, 36, 0.28);
}

.tier-low {
    color: var(--bad);
    background: rgba(248, 113, 113, 0.12);
    border: 1px solid rgba(248, 113, 113, 0.28);
}

.prediction-value-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-top: 6px;
}

.prediction-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 36px;
    font-weight: 800;
    color: var(--ink-primary);
    line-height: 1.08;
}

.prediction-pct-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    color: var(--ink-secondary);
}

.prediction-caption {
    font-size: 12px;
    color: var(--ink-secondary);
    margin-top: 4px;
}

.meter-track {
    width: 100%;
    height: 8px;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 12px;
}

.meter-fill {
    height: 100%;
    width: var(--target-pct, 50%);
    background: linear-gradient(90deg, #38bdf8 0%, #2563eb 55%, #6366f1 100%);
    border-radius: 999px;
    animation: meterSpring 0.85s var(--spring) both;
}

.meter-scale {
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    color: var(--ink-muted);
    margin-top: 4px;
}

.spec-table {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 4px 18px;
}

.spec-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 8px;
    border-bottom: 1px solid var(--border-light);
    border-radius: 6px;
    font-size: 12px;
    transition: background 0.18s var(--smooth);
}

.spec-item:hover {
    background: rgba(255, 255, 255, 0.03);
}

.spec-label {
    color: var(--ink-secondary);
}

.spec-value {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    color: var(--ink-primary);
    font-size: 11.5px;
}

.bottom-telemetry-box {
    margin-top: 14px;
    padding: 12px 14px;
    border-radius: 12px;
    background: var(--surface-muted);
    border: 1px solid var(--border-light);
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
}

.mini-metric {
    display: flex;
    flex-direction: column;
    gap: 2px;
}

.mini-metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-muted);
}

.mini-metric-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    font-weight: 700;
    color: #93c5fd;
}

.empty-panel {
    background: var(--surface-muted);
    border: 1px dashed rgba(255, 255, 255, 0.14);
    border-radius: 14px;
    padding: 24px 18px;
    text-align: center;
    margin-bottom: 14px;
}

.empty-icon {
    color: #93c5fd;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

.empty-title {
    font-size: 15px;
    font-weight: 700;
    color: var(--ink-primary);
    margin: 8px 0 4px 0;
}

.empty-text {
    font-size: 12px;
    color: var(--ink-secondary);
}

.help-callout {
    background: var(--accent-soft);
    border: 1px solid var(--border-accent);
    border-radius: 14px;
    padding: 12px 16px;
    margin-top: 14px;
    font-size: 11.5px;
    color: var(--ink-secondary);
    line-height: 1.5;
}

.help-callout strong {
    color: #93c5fd;
}

.app-footer {
    text-align: center;
    font-size: 11px;
    color: var(--ink-muted);
    margin-top: 18px;
}

@media (max-width: 768px) {
    .block-container {
        padding: 0.8rem 1rem 1.2rem 1rem !important;
    }
    .top-shell {
        flex-direction: column;
        align-items: flex-start;
        padding: 14px 18px;
        margin-bottom: 24px;
    }
    .header-right {
        width: 100%;
        justify-content: flex-start;
    }
    div[data-testid="stVerticalBlockBorderWrapper"],
    .result-card {
        min-height: 0 !important;
    }
    .spec-table,
    .bottom-telemetry-box {
        grid-template-columns: 1fr;
    }
    .stFormSubmitButton {
        justify-content: stretch !important;
    }
    .stFormSubmitButton button {
        width: 100% !important;
    }
}

/* Keyframes */
@keyframes headerEnter {
    from {
        opacity: 0;
        transform: translateY(-8px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes motionEnter {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes springPop {
    0% {
        opacity: 0;
        transform: scale(0.97) translateY(6px);
    }
    100% {
        opacity: 1;
        transform: scale(1) translateY(0);
    }
}

@keyframes meterSpring {
    from {
        width: 0%;
    }
    to {
        width: var(--target-pct, 50%);
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}
"""

st.set_page_config(
    page_title="BatteryIQ | Battery Intelligence",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# 2. RESOURCES & HELPERS
# =========================================================

@st.cache_resource
def load_ml_assets(model_path: Path, encoder_path: Path) -> tuple[Any, Any]:
    if not model_path.exists() or not encoder_path.exists():
        raise FileNotFoundError(
            f"Missing model or encoder file.\nModel: {model_path}\nEncoder: {encoder_path}"
        )
    model = joblib.load(model_path)
    encoder = joblib.load(encoder_path)
    classes = getattr(encoder, "classes_", None)
    if classes is None or len(classes) == 0:
        raise ValueError("The network encoder contains no classes.")
    return model, encoder


def match_network_option(network_options: list[Any], hint: str) -> Any:
    hint_lower = hint.lower()
    for opt in network_options:
        if hint_lower in str(opt).lower():
            return opt
    return network_options[0]


def init_session_state(network_options: list[Any]) -> None:
    st.session_state.setdefault("battery_prediction", None)
    st.session_state.setdefault("battery_details", None)
    st.session_state.setdefault("battery_payload_raw", None)
    st.session_state.setdefault("active_preset", None)
    st.session_state.setdefault("run_counter", 0)

    st.session_state.setdefault("battery_capacity", 4500)
    st.session_state.setdefault("battery_age", 12)
    st.session_state.setdefault("charge_cycles", 500)
    st.session_state.setdefault("phone_temp", 39.7)
    st.session_state.setdefault("screen_brightness", 45)
    st.session_state.setdefault("network_type", network_options[0])
    st.session_state.setdefault("screen_time", 4.6)
    st.session_state.setdefault("gaming_hours", 0.9)
    st.session_state.setdefault("apps_open", 13)
    st.session_state.setdefault("power_saving_mode", False)


def apply_preset(preset_name: str, network_options: list[Any]) -> None:
    preset = PRESET_PROFILES[preset_name]
    st.session_state["active_preset"] = preset_name
    st.session_state["battery_capacity"] = preset["battery_capacity"]
    st.session_state["battery_age"] = preset["battery_age"]
    st.session_state["charge_cycles"] = preset["charge_cycles"]
    st.session_state["phone_temp"] = preset["phone_temp"]
    st.session_state["screen_brightness"] = preset["screen_brightness"]
    st.session_state["network_type"] = match_network_option(network_options, preset["network_hint"])
    st.session_state["screen_time"] = preset["screen_time"]
    st.session_state["gaming_hours"] = preset["gaming_hours"]
    st.session_state["apps_open"] = preset["apps_open"]
    st.session_state["power_saving_mode"] = preset["power_saving_mode"]


def sync_preset_highlight(active_preset: str | None) -> None:
    """Marks the selected preset button in the parent DOM with zero movement."""
    preset_js = "null" if active_preset is None else html.escape(active_preset)
    components.html(
        f"""
        <script>
        (function() {{
            const activeName = { "null" if active_preset is None else f'"{preset_js}"' };
            const presetNames = ["Light Daily", "Heavy Gamer", "Battery Saver"];
            const doc = window.parent.document;
            const buttons = doc.querySelectorAll('div[data-testid="stButton"] button');
            buttons.forEach((btn) => {{
                const label = (btn.innerText || "").trim();
                if (!presetNames.includes(label)) return;
                btn.style.transform = 'none';
                btn.style.translate = 'none';
                btn.style.top = 'auto';
                if (activeName && label === activeName) {{
                    btn.classList.add('bq-preset-active');
                    btn.style.background = 'linear-gradient(135deg, #38bdf8 0%, #2563eb 100%)';
                    btn.style.color = '#ffffff';
                    btn.style.fontWeight = '700';
                    btn.style.border = '1px solid #e0f2fe';
                    btn.style.boxShadow = '0 0 20px rgba(56, 189, 248, 0.55)';
                }} else {{
                    btn.classList.remove('bq-preset-active');
                    btn.style.background = 'rgba(16, 20, 29, 0.9)';
                    btn.style.color = '#94a3b8';
                    btn.style.fontWeight = '600';
                    btn.style.border = '1px solid rgba(255, 255, 255, 0.09)';
                    btn.style.boxShadow = 'none';
                }}
            }});
        }})();
        </script>
        """,
        height=0,
    )


def trigger_dom_motion(run_id: int) -> None:
    """Re-triggers CSS entrance and meter animations on the parent document."""
    components.html(
        f"""
        <script>
        (function() {{
            const runKey = {run_id};
            if (!runKey) return;
            const doc = window.parent.document;
            const targets = doc.querySelectorAll('.result-card, .prediction-hero, .meter-fill');
            targets.forEach((el) => {{
                el.style.animation = 'none';
                void el.offsetWidth;
                el.style.animation = '';
            }});
        }})();
        </script>
        """,
        height=0,
    )


def build_feature_dataframe(model: Any, encoder: Any, payload: dict[str, Any]) -> pd.DataFrame:
    encoded_network = encoder.transform([payload["network_type"]])[0]

    features = pd.DataFrame([{
        "battery_capacity_mah": payload["battery_capacity"],
        "screen_brightness_pct": payload["screen_brightness"],
        "screen_time_hours": payload["screen_time"],
        "apps_open": payload["apps_open"],
        "gaming_hours": payload["gaming_hours"],
        "phone_temp_c": payload["phone_temp"],
        "battery_age_months": payload["battery_age"],
        "charge_cycles": payload["charge_cycles"],
        "power_saving_mode": int(bool(payload["power_saving_mode"])),
        "network_type": encoded_network,
    }])

    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        missing = [col for col in expected if col not in features.columns]
        if missing:
            raise ValueError(f"Missing expected model features: {missing}")
        features = features[expected]

    return features


def format_summary_details(payload: dict[str, Any]) -> dict[str, str]:
    return {
        "Battery capacity": f"{payload['battery_capacity']:,} mAh",
        "Battery age": f"{payload['battery_age']} mos",
        "Charge cycles": f"{payload['charge_cycles']:,}",
        "Device temperature": f"{payload['phone_temp']:.1f} °C",
        "Screen brightness": f"{payload['screen_brightness']}%",
        "Screen time": f"{payload['screen_time']:.1f} hrs",
        "Gaming duration": f"{payload['gaming_hours']:.1f} hrs",
        "Network profile": str(payload["network_type"]),
        "Background apps": str(payload["apps_open"]),
        "Power saving": "Enabled" if payload["power_saving_mode"] else "Disabled",
    }


def classify_runtime(hours: float) -> tuple[str, str]:
    if hours >= 14.0:
        return "EXTENDED RUNTIME", "tier-high"
    if hours >= 7.0:
        return "MODERATE RUNTIME", "tier-mid"
    return "HEAVY DRAIN", "tier-low"


def compute_bottom_metrics(raw_payload: dict[str, Any] | None) -> tuple[str, str, str]:
    if not raw_payload:
        return "4,500 mAh", "500 cycles", "39.7°C (Warm)"
    cap = f"{int(raw_payload['battery_capacity']):,} mAh"
    cycles = f"{int(raw_payload['charge_cycles']):,} cyc"
    temp_val = float(raw_payload["phone_temp"])
    thermal_tag = "Cool" if temp_val < 36.0 else ("Warm" if temp_val <= 41.0 else "Hot")
    return cap, cycles, f"{temp_val:.1f}°C ({thermal_tag})"


def render_summary_rows(details: dict[str, str], keys: list[str]) -> str:
    rows = []
    for key in keys:
        safe_k = html.escape(key)
        safe_v = html.escape(details.get(key, "—"))
        rows.append(
            f'<div class="spec-item">'
            f'<span class="spec-label">{safe_k}</span>'
            f'<span class="spec-value">{safe_v}</span>'
            f"</div>"
        )
    return "\n".join(rows)


def render_header() -> None:
    st.markdown(
        f"""
        <div class="top-shell">
            <div class="brand-cluster">
                <div class="brand-badge">{BATTERY_ICON_SVG}</div>
                <div class="brand-text-col">
                    <span class="brand-name">BatteryIQ</span>
                    <span class="brand-desc">Smartphone battery life prediction</span>
                </div>
            </div>
            <div class="header-right">
                <span class="header-meta">10 TELEMETRY SIGNALS</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_panel(
    prediction: float | None,
    details: dict[str, str] | None,
    raw_payload: dict[str, Any] | None,
) -> None:
    cap_txt, cycles_txt, temp_txt = compute_bottom_metrics(raw_payload)
    bottom_box_html = (
        '<div class="bottom-telemetry-box">'
        f'<div class="mini-metric"><span class="mini-metric-label">Capacity</span><span class="mini-metric-val">{html.escape(cap_txt)}</span></div>'
        f'<div class="mini-metric"><span class="mini-metric-label">Wear</span><span class="mini-metric-val">{html.escape(cycles_txt)}</span></div>'
        f'<div class="mini-metric"><span class="mini-metric-label">Thermal</span><span class="mini-metric-val">{html.escape(temp_txt)}</span></div>'
        "</div>"
    )
    help_html = (
        '<div class="help-callout"><strong>How BatteryIQ works:</strong> '
        "Your device specifications and usage behaviour are passed to the trained Machine Learning model to estimate battery life.</div>"
    )

    if prediction is not None and details is not None:
        clamped_hours = max(0.0, prediction)
        pct = max(4, min(100, int((clamped_hours / 24.0) * 100)))
        tier_label, tier_class = classify_runtime(clamped_hours)
        rows_html = render_summary_rows(details, SUMMARY_KEYS)

        card_html = (
            f'<div class="result-card">'
            f'<div>'
            f'<div class="card-header"><div><div class="card-title">Prediction Overview</div>'
            f'<div class="card-subtitle">Estimated runtime and input telemetry</div></div></div>'
            f'<div class="prediction-hero">'
            f'<div class="prediction-top-row"><span class="prediction-kicker">Estimated Battery Life</span>'
            f'<span class="tier-badge {tier_class}">{tier_label}</span></div>'
            f'<div class="prediction-value-row"><span class="prediction-value">{clamped_hours:.2f} hrs</span>'
            f'<span class="prediction-pct-badge">{pct}% OF 24H</span></div>'
            f'<div class="prediction-caption">Single-charge Machine Learning estimate</div>'
            f'<div class="meter-track"><div class="meter-fill" style="--target-pct: {pct}%;"></div></div>'
            f'<div class="meter-scale"><span>0h</span><span>12h</span><span>24h</span></div>'
            f'</div>'
            f'<div class="spec-table">{rows_html}</div>'
            f'</div>'
            f'<div>{bottom_box_html}{help_html}</div>'
            f'</div>'
        )
    else:
        card_html = (
            f'<div class="result-card">'
            f'<div>'
            f'<div class="card-header"><div><div class="card-title">Prediction Overview</div>'
            f'<div class="card-subtitle">Estimated runtime and input telemetry</div></div></div>'
            f'<div class="empty-panel">'
            f'<div class="empty-icon">{BATTERY_ICON_SVG}</div>'
            f'<div class="empty-title">No Prediction Yet</div>'
            f'<div class="empty-text">Pick a scenario preset or enter device details on the right, then click Predict Battery Life.</div>'
            f'</div>'
            f'<div class="spec-table">'
            f'<div class="spec-item"><span class="spec-label">01 · Specs</span><span class="spec-value">Input</span></div>'
            f'<div class="spec-item"><span class="spec-label">02 · Usage</span><span class="spec-value">Analyse</span></div>'
            f'<div class="spec-item"><span class="spec-label">03 · Model</span><span class="spec-value">Predict</span></div>'
            f'<div class="spec-item"><span class="spec-label">04 · Output</span><span class="spec-value">Hours</span></div>'
            f'</div>'
            f'</div>'
            f'<div>{bottom_box_html}{help_html}</div>'
            f'</div>'
        )

    st.markdown(card_html, unsafe_allow_html=True)


def render_input_panel(network_options: list[Any]) -> tuple[bool, dict[str, Any]]:
    active_preset = st.session_state.get("active_preset")
    selected_badge = (
        f'<span class="preset-selected-tag">Selected: {html.escape(active_preset)}</span>'
        if active_preset
        else ""
    )

    with st.container(border=True):
        st.markdown(
            '<div class="card-header">'
            '<div><div class="card-title">Enter Device Details</div>'
            '<div class="card-subtitle">Configure hardware specifications, usage habits, and power settings</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="preset-strip-row">'
            f'<span class="preset-strip-label">Quick Scenario Presets</span>'
            f'{selected_badge}'
            f'</div>',
            unsafe_allow_html=True,
        )
        p1, p2, p3 = st.columns(3)

        for col, name, key in [
            (p1, "Light Daily", "preset_light"),
            (p2, "Heavy Gamer", "preset_gamer"),
            (p3, "Battery Saver", "preset_saver"),
        ]:
            is_selected = active_preset == name
            with col:
                if st.button(
                    name,
                    key=key,
                    use_container_width=True,
                    type="primary" if is_selected else "secondary",
                ):
                    apply_preset(name, network_options)
                    st.rerun()

        with st.form("battery_form"):
            st.markdown('<div class="section-label">Device Specifications</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                battery_capacity = st.number_input(
                    "Battery capacity (mAh)", min_value=500, max_value=10000, step=100, key="battery_capacity"
                )
            with c2:
                battery_age = st.number_input(
                    "Battery age (months)", min_value=0, max_value=120, key="battery_age"
                )
            with c3:
                charge_cycles = st.number_input(
                    "Charge cycles", min_value=0, max_value=5000, step=50, key="charge_cycles"
                )

            c4, c5, c6 = st.columns(3)
            with c4:
                phone_temp = st.number_input(
                    "Phone temperature (°C)", min_value=0.0, max_value=100.0, step=0.1, format="%.1f", key="phone_temp"
                )
            with c5:
                screen_brightness = st.number_input(
                    "Screen brightness (%)", min_value=0, max_value=100, key="screen_brightness"
                )
            with c6:
                network_type = st.selectbox("Network type", options=network_options, key="network_type")

            st.markdown('<div class="section-label">Usage &amp; Power Management</div>', unsafe_allow_html=True)
            u1, u2, u3 = st.columns(3)
            with u1:
                screen_time = st.number_input(
                    "Screen time (hours)", min_value=0.0, max_value=24.0, step=0.1, format="%.1f", key="screen_time"
                )
            with u2:
                gaming_hours = st.number_input(
                    "Gaming time (hours)", min_value=0.0, max_value=24.0, step=0.1, format="%.1f", key="gaming_hours"
                )
            with u3:
                apps_open = st.number_input(
                    "Apps open", min_value=0, max_value=100, key="apps_open"
                )

            power_saving_mode = st.checkbox("Power saving mode is enabled", key="power_saving_mode")

            submitted = st.form_submit_button(
                "Predict Battery Life  →",
                use_container_width=False,
                type="primary",
            )

    payload = {
        "battery_capacity": battery_capacity,
        "battery_age": battery_age,
        "phone_temp": phone_temp,
        "charge_cycles": charge_cycles,
        "screen_brightness": screen_brightness,
        "screen_time": screen_time,
        "apps_open": apps_open,
        "gaming_hours": gaming_hours,
        "network_type": network_type,
        "power_saving_mode": power_saving_mode,
    }
    return submitted, payload


# =========================================================
# 3. MAIN APPLICATION
# =========================================================

def main() -> None:
    st.markdown(f"<style>{APP_CSS}</style>", unsafe_allow_html=True)

    try:
        model, encoder = load_ml_assets(MODEL_PATH, ENCODER_PATH)
    except Exception as exc:
        st.error(
            "Unable to load the Machine Learning model or network encoder. "
            "Verify that the file paths exist and are compatible."
        )
        st.code(str(exc))
        st.stop()

    network_options = encoder.classes_.tolist()
    init_session_state(network_options)
    render_header()

    st.markdown(
        '''
        <div class="header-tagline">
            Understand your battery.
            <span>Predict your runtime.</span>
            Make every charge smarter.
        </div>
        ''',
        unsafe_allow_html=True,
    )

    prediction_col, input_col = st.columns([1, 1], gap="large")

    with input_col:
        submitted, payload = render_input_panel(network_options)

    if submitted:
        if payload["gaming_hours"] > payload["screen_time"]:
            st.warning(
                "Gaming time is set higher than total screen time—predictions may reflect an unusual usage profile."
            )

        st.session_state.battery_prediction = None
        st.session_state.battery_details = None
        try:
            features_df = build_feature_dataframe(model, encoder, payload)
            raw_pred = float(model.predict(features_df)[0])
            if not pd.notna(raw_pred):
                raise ValueError("Model returned a non-numeric or NaN prediction.")

            st.session_state.battery_prediction = raw_pred
            st.session_state.battery_details = format_summary_details(payload)
            st.session_state.battery_payload_raw = dict(payload)
            st.session_state.active_preset = None
            st.session_state.run_counter += 1
            st.rerun()
        except Exception as exc:
            st.session_state.active_preset = None
            st.error("Unable to generate the prediction.")
            st.code(str(exc))

    with prediction_col:
        render_prediction_panel(
            st.session_state.battery_prediction,
            st.session_state.battery_details,
            st.session_state.battery_payload_raw,
        )

    sync_preset_highlight(st.session_state.get("active_preset"))

    if st.session_state.run_counter > 0:
        trigger_dom_motion(st.session_state.run_counter)

    st.markdown(
        '<div class="app-footer">BatteryIQ · Smart Smartphone Battery Analytics</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
PSC-96: Concept-Style Dual-AI Icon Protocol & Frontic Mechanistic Tracing Harness
=================================================================================
Implements a constrained, zero-speech Lewis-signaling communication channel between
two agents (Encoder -> Decoder) modeled on Asmodee's *Concept* party game (~118
universal semantic icons with hierarchical `?` Main Concept and `!` Sub-Concept
markers) bridged to the archived Frontic synthetic grammar and Frontic Resistance
Score (LESM).

Charter v2.4 Compliance:
  - Zero monolithic LLMs: runs deterministically via symbolic micro-card activation
    (--mode symbolic) or dispatches to local PSC swarm endpoints (--mode live).
  - Python 3.6+ compatible (no PEP 604 union syntax).

Usage:
  python3 bin/psc_concept_frontic_trace.py --benchmark
  python3 bin/psc_concept_frontic_trace.py --trace "Bloom Filter"
  python3 bin/psc_concept_frontic_trace.py --trace "Titanic" --ambiguity 0.25 --json
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Set, Tuple

# ==============================================================================
# 1. STANDARDIZED 118-ICON SEMANTIC BOARD (MODELED ON ASMODEE CONCEPT)
# ==============================================================================
ICON_BOARD: Dict[str, List[str]] = {
    "ENTITY_TYPE": [
        "OBJECT", "PERSON", "ANIMAL", "PLANT", "BUILDING", "VEHICLE", "MACHINE",
        "TOOL", "FOOD", "LIQUID", "GAS", "MINERAL", "CELESTIAL", "PLACE",
        "EVENT", "IDEA", "RULE", "LANGUAGE", "STORY", "MUSIC", "ART", "GAME",
        "SCIENCE", "MATH", "CODE", "NETWORK", "SIGNAL", "MEMORY", "CHIP",
    ],
    "ATTRIBUTES": [
        "BIG", "SMALL", "FAST", "SLOW", "HOT", "COLD", "HEAVY", "LIGHT",
        "HARD", "SOFT", "SHARP", "ROUND", "FLAT", "HOLLOW", "SOLID", "TRANSPARENT",
        "BRIGHT", "DARK", "LOUD", "SILENT", "OLD", "NEW", "RARE", "COMMON",
        "RED", "BLUE", "GREEN", "YELLOW", "WHITE", "BLACK",
    ],
    "ACTIONS_PROCESSES": [
        "MOVE", "FLY", "FLOAT", "SINK", "SPIN", "FLOW", "SPLIT", "MERGE",
        "FILTER", "COMPRESS", "EXPAND", "HASH", "ROUTE", "STORE", "SEARCH",
        "MEASURE", "COMPUTE", "HEAL", "GROW", "DECAY", "HIDE", "REVEAL",
        "CONNECT", "BLOCK", "SWITCH",
    ],
    "DOMAINS_CONTEXT": [
        "WATER", "AIR", "FIRE", "EARTH", "SPACE", "TIME", "ELECTRICITY",
        "MAGNETISM", "OPTICS", "ACOUSTICS", "BIOLOGY", "HISTORY", "PHYSICS",
        "ARCHITECTURE", "SECURITY", "PROBABILITY", "PARALLEL", "ANALOG",
        "DIGITAL", "HARDWARE",
    ],
    "RELATIONS_STATES": [
        "PART_OF", "OPPOSITE", "INSIDE", "OUTSIDE", "BEFORE", "AFTER",
        "ZERO", "ONE", "MANY", "INFINITE", "CYCLE", "BOUNDARY", "FAULT",
        "SYNERGY",
    ],
}

ALL_ICONS: Set[str] = {icon for group in ICON_BOARD.values() for icon in group}
ICON_TO_CATEGORY: Dict[str, str] = {
    icon: cat for cat, icons in ICON_BOARD.items() for icon in icons
}

# ==============================================================================
# 2. CONCEPT LEXICON (GROUND-TRUTH SEMANTIC SIGNATURES FOR MECHANISTIC TRACING)
# ==============================================================================
# Each entry defines:
#   main:      Primary `?` icon + core modifiers (weight 2.5x)
#   subs:      Ordered list of `!k` sub-concept clusters (weight 1.0x each)
#   domain:    Category label for benchmark reporting
CONCEPT_LEXICON: Dict[str, Dict] = {
    "Titanic": {
        "domain": "classic_concept",
        "main": ("VEHICLE", ["WATER", "BIG", "OLD"]),
        "subs": [
            ("EVENT", ["SINK", "COLD", "WATER"]),
            ("STORY", ["HISTORY", "FAMOUS" if "FAMOUS" in ALL_ICONS else "RARE", "MANY"]),
        ],
    },
    "Solar Eclipse": {
        "domain": "science",
        "main": ("EVENT", ["CELESTIAL", "SPACE", "DARK"]),
        "subs": [
            ("OPTICS", ["BRIGHT", "HIDE", "ROUND"]),
            ("TIME", ["RARE", "CYCLE", "SHADOW" if "SHADOW" in ALL_ICONS else "BLACK"]),
        ],
    },
    "Bloom Filter": {
        "domain": "computer_science",
        "main": ("CODE", ["FILTER", "PROBABILITY", "SMALL"]),
        "subs": [
            ("MATH", ["HASH", "FAST", "MEMORY"]),
            ("RULE", ["ZERO", "BOUNDARY", "SEARCH"]),
        ],
    },
    "Xeon Phi 7120P": {
        "domain": "psc_hardware",
        "main": ("CHIP", ["PARALLEL", "MANY", "HARDWARE"]),
        "subs": [
            ("MACHINE", ["COMPUTE", "FAST", "MATH"]),
            ("NETWORK", ["CYCLE", "MEMORY", "DIGITAL"]),
        ],
    },
    "Analog Crossbar": {
        "domain": "psc_hardware",
        "main": ("HARDWARE", ["ANALOG", "ELECTRICITY", "MATH"]),
        "subs": [
            ("SIGNAL", ["FLOW", "PARALLEL", "FAST"]),
            ("CHIP", ["CONNECT", "COMPUTE", "ZERO"]),
        ],
    },
    "Ring Buffer": {
        "domain": "computer_science",
        "main": ("MEMORY", ["CYCLE", "STORE", "BOUNDARY"]),
        "subs": [
            ("CODE", ["FLOW", "FAST", "FIXED" if "FIXED" in ALL_ICONS else "SOLID"]),
            ("SIGNAL", ["BEFORE", "AFTER", "COMPRESS"]),
        ],
    },
    "Tang Nano 9K": {
        "domain": "psc_hardware",
        "main": ("CHIP", ["SMALL", "SWITCH", "HARDWARE"]),
        "subs": [
            ("SIGNAL", ["ROUTE", "FILTER", "FAST"]),
            ("MACHINE", ["HEAL", "GROW", "FAULT"]),
        ],
    },
    "Active Noise Cancellation": {
        "domain": "science",
        "main": ("SIGNAL", ["ACOUSTICS", "OPPOSITE", "SILENT"]),
        "subs": [
            ("PHYSICS", ["LOUD", "BLOCK", "MERGE"]),
            ("MACHINE", ["MEASURE", "FAST", "ELECTRICITY"]),
        ],
    },
    "Submarine": {
        "domain": "classic_concept",
        "main": ("VEHICLE", ["WATER", "INSIDE", "HIDE"]),
        "subs": [
            ("MACHINE", ["SINK", "FLOAT", "HOLLOW"]),
            ("OBJECT", ["DARK", "SILENT", "HEAVY"]),
        ],
    },
    "Firewall": {
        "domain": "computer_science",
        "main": ("RULE", ["NETWORK", "SECURITY", "BLOCK"]),
        "subs": [
            ("CODE", ["FILTER", "BOUNDARY", "SIGNAL"]),
            ("EVENT", ["FAULT", "MEASURE", "FAST"]),
        ],
    },
    # ---- Expansion pack (PSC-96 Phase 1: playable web game, 24 concepts) ----
    "Volcano": {
        "domain": "classic_concept",
        "main": ("PLACE", ["EARTH", "FIRE", "BIG"]),
        "subs": [
            ("EVENT", ["HOT", "LOUD", "FLOW"]),
            ("MINERAL", ["DARK", "SOLID", "RARE"]),
        ],
    },
    "Piano": {
        "domain": "classic_concept",
        "main": ("OBJECT", ["MUSIC", "BIG", "BLACK"]),
        "subs": [
            ("MACHINE", ["SWITCH", "MANY", "WHITE"]),
            ("ACOUSTICS", ["SOFT", "LOUD", "CYCLE"]),
        ],
    },
    "Bicycle": {
        "domain": "classic_concept",
        "main": ("VEHICLE", ["SMALL", "LIGHT", "SPIN"]),
        "subs": [
            ("MACHINE", ["MOVE", "CYCLE", "FAST"]),
            ("PERSON", ["MOVE", "SMALL", "COMMON"]),
        ],
    },
    "Lighthouse": {
        "domain": "classic_concept",
        "main": ("BUILDING", ["WATER", "BRIGHT", "SIGNAL"]),
        "subs": [
            ("OPTICS", ["ROUND", "SPIN", "BRIGHT"]),
            ("EVENT", ["DARK", "WATER", "BEFORE"]),
        ],
    },
    "Telescope": {
        "domain": "science",
        "main": ("TOOL", ["OPTICS", "SPACE", "MEASURE"]),
        "subs": [
            ("OBJECT", ["HOLLOW", "ROUND", "SMALL"]),
            ("CELESTIAL", ["BIG", "SEARCH", "REVEAL"]),
        ],
    },
    "Thunderstorm": {
        "domain": "science",
        "main": ("EVENT", ["AIR", "ELECTRICITY", "DARK"]),
        "subs": [
            ("ACOUSTICS", ["LOUD", "FAST", "SHARP"]),
            ("LIQUID", ["SINK", "COLD", "MANY"]),
        ],
    },
    "Honeybee": {
        "domain": "classic_concept",
        "main": ("ANIMAL", ["FLY", "SMALL", "YELLOW"]),
        "subs": [
            ("FOOD", ["STORE", "SOFT", "COMMON"]),
            ("PLANT", ["CONNECT", "GROW", "MANY"]),
        ],
    },
    "Rainbow": {
        "domain": "science",
        "main": ("EVENT", ["OPTICS", "WATER", "BRIGHT"]),
        "subs": [
            ("OPTICS", ["ROUND", "MANY", "RARE"]),
            ("SIGNAL", ["RED", "BLUE", "GREEN"]),
        ],
    },
    "Clock": {
        "domain": "classic_concept",
        "main": ("MACHINE", ["TIME", "ROUND", "SPIN"]),
        "subs": [
            ("TOOL", ["MEASURE", "CYCLE", "SMALL"]),
            ("MATH", ["DIGITAL", "MANY", "SOLID"]),
        ],
    },
    "Library": {
        "domain": "classic_concept",
        "main": ("BUILDING", ["STORY", "STORE", "SILENT"]),
        "subs": [
            ("MEMORY", ["OLD", "MANY", "SEARCH"]),
            ("PERSON", ["IDEA", "SOFT", "COMMON"]),
        ],
    },
    "Refrigerator": {
        "domain": "classic_concept",
        "main": ("MACHINE", ["COLD", "FOOD", "STORE"]),
        "subs": [
            ("OBJECT", ["HOLLOW", "BIG", "WHITE"]),
            ("ELECTRICITY", ["SWITCH", "HOLLOW", "CYCLE"]),
        ],
    },
    "Microscope": {
        "domain": "science",
        "main": ("TOOL", ["SCIENCE", "OPTICS", "SMALL"]),
        "subs": [
            ("BIOLOGY", ["REVEAL", "SMALL", "MEASURE"]),
            ("OBJECT", ["TRANSPARENT", "FLAT", "HARD"]),
        ],
    },
    "Parachute": {
        "domain": "classic_concept",
        "main": ("OBJECT", ["AIR", "FLOAT", "SOFT"]),
        "subs": [
            ("VEHICLE", ["FLY", "SINK", "BIG"]),
            ("EVENT", ["SLOW", "HEAVY", "BOUNDARY"]),
        ],
    },
    "Neural Network": {
        "domain": "computer_science",
        "main": ("NETWORK", ["MEMORY", "CONNECT", "MANY"]),
        "subs": [
            ("MATH", ["COMPUTE", "PARALLEL", "DIGITAL"]),
            ("IDEA", ["GROW", "SEARCH", "HEAL"]),
        ],
    },
    "Quicksort": {
        "domain": "computer_science",
        "main": ("CODE", ["SPLIT", "FAST", "MATH"]),
        "subs": [
            ("RULE", ["BEFORE", "AFTER", "CYCLE"]),
            ("MEMORY", ["SMALL", "STORE", "ONE"]),
        ],
    },
    # ---- Expansion pack v2 (PSC-96: 100-concept multi-domain lexicon) ----
    # Classic & Everyday (+14 -> 25)
    "Compass": {
        "domain": "classic_concept",
        "main": ("TOOL", ["MAGNETISM", "EARTH", "ROUND"]),
        "subs": [
            ("SIGNAL", ["ROUTE", "SEARCH", "ONE"]),
            ("OBJECT", ["SMALL", "LIGHT", "OLD"]),
        ],
    },
    "Hourglass": {
        "domain": "classic_concept",
        "main": ("OBJECT", ["TIME", "TRANSPARENT", "FLOW"]),
        "subs": [
            ("MINERAL", ["SMALL", "SINK", "SLOW"]),
            ("TOOL", ["OPPOSITE", "BEFORE", "AFTER"]),
        ],
    },
    "Hot Air Balloon": {
        "domain": "classic_concept",
        "main": ("VEHICLE", ["AIR", "HOT", "FLOAT"]),
        "subs": [
            ("GAS", ["FIRE", "EXPAND", "BIG"]),
            ("OBJECT", ["ROUND", "BRIGHT", "SLOW"]),
        ],
    },
    "Igloo": {
        "domain": "classic_concept",
        "main": ("BUILDING", ["COLD", "WHITE", "ROUND"]),
        "subs": [
            ("WATER", ["SOLID", "HARD", "BOUNDARY"]),
            ("PERSON", ["INSIDE", "HOT", "SMALL"]),
        ],
    },
    "Cactus": {
        "domain": "classic_concept",
        "main": ("PLANT", ["SHARP", "GREEN", "HOT"]),
        "subs": [
            ("LIQUID", ["STORE", "INSIDE", "RARE"]),
            ("PLACE", ["EARTH", "BRIGHT", "SLOW"]),
        ],
    },
    "Diamond": {
        "domain": "classic_concept",
        "main": ("MINERAL", ["HARD", "TRANSPARENT", "RARE"]),
        "subs": [
            ("EARTH", ["COMPRESS", "HOT", "OLD"]),
            ("OPTICS", ["BRIGHT", "SHARP", "WHITE"]),
        ],
    },
    "Boomerang": {
        "domain": "classic_concept",
        "main": ("TOOL", ["FLY", "SPIN", "CYCLE"]),
        "subs": [
            ("AIR", ["MOVE", "BEFORE", "AFTER"]),
            ("GAME", ["FAST", "LIGHT", "OUTSIDE"]),
        ],
    },
    "Stethoscope": {
        "domain": "classic_concept",
        "main": ("TOOL", ["ACOUSTICS", "BIOLOGY", "HEAL"]),
        "subs": [
            ("PERSON", ["INSIDE", "MEASURE", "CYCLE"]),
            ("SIGNAL", ["SOFT", "CONNECT", "HOLLOW"]),
        ],
    },
    "Guillotine": {
        "domain": "classic_concept",
        "main": ("MACHINE", ["HISTORY", "SHARP", "SINK"]),
        "subs": [
            ("EVENT", ["FAST", "HEAVY", "SPLIT"]),
            ("RULE", ["OLD", "FAULT", "RED"]),
        ],
    },
    "Kaleidoscope": {
        "domain": "classic_concept",
        "main": ("TOOL", ["OPTICS", "SPIN", "ART"]),
        "subs": [
            ("OBJECT", ["HOLLOW", "ROUND", "SYNERGY"]),
            ("SIGNAL", ["TRANSPARENT", "RED", "YELLOW"]),
        ],
    },
    "Thermos": {
        "domain": "classic_concept",
        "main": ("OBJECT", ["LIQUID", "HOT", "COLD"]),
        "subs": [
            ("BOUNDARY", ["HOLLOW", "INSIDE", "OUTSIDE"]),
            ("MACHINE", ["STORE", "SILENT", "SMALL"]),
        ],
    },
    "Suspension Bridge": {
        "domain": "classic_concept",
        "main": ("BUILDING", ["CONNECT", "WATER", "BIG"]),
        "subs": [
            ("ARCHITECTURE", ["HEAVY", "ROUTE", "BOUNDARY"]),
            ("AIR", ["OUTSIDE", "SOLID", "SYNERGY"]),
        ],
    },
    "Lock and Key": {
        "domain": "classic_concept",
        "main": ("TOOL", ["SECURITY", "BLOCK", "REVEAL"]),
        "subs": [
            ("OBJECT", ["SMALL", "HARD", "INSIDE"]),
            ("RULE", ["ONE", "CONNECT", "SWITCH"]),
        ],
    },
    "Espresso Machine": {
        "domain": "classic_concept",
        "main": ("MACHINE", ["LIQUID", "HOT", "COMPRESS"]),
        "subs": [
            ("FOOD", ["DARK", "FAST", "PLANT"]),
            ("GAS", ["WATER", "FLOW", "LOUD"]),
        ],
    },
    # Nature, Animals & Earth Phenomena (16)
    "Octopus": {
        "domain": "nature_animals",
        "main": ("ANIMAL", ["WATER", "MANY", "SOFT"]),
        "subs": [
            ("MEMORY", ["HIDE", "DARK", "LIQUID"]),
            ("BIOLOGY", ["SWITCH", "FAST", "RARE"]),
        ],
    },
    "Chameleon": {
        "domain": "nature_animals",
        "main": ("ANIMAL", ["HIDE", "GREEN", "SLOW"]),
        "subs": [
            ("OPTICS", ["SWITCH", "RED", "YELLOW"]),
            ("PLANT", ["INSIDE", "RARE", "SILENT"]),
        ],
    },
    "Bat": {
        "domain": "nature_animals",
        "main": ("ANIMAL", ["FLY", "DARK", "ACOUSTICS"]),
        "subs": [
            ("SIGNAL", ["SEARCH", "OPPOSITE", "FAST"]),
            ("PLACE", ["INSIDE", "EARTH", "BLACK"]),
        ],
    },
    "Venus Flytrap": {
        "domain": "nature_animals",
        "main": ("PLANT", ["ANIMAL", "SWITCH", "FAST"]),
        "subs": [
            ("FOOD", ["INSIDE", "BLOCK", "SHARP"]),
            ("BIOLOGY", ["GREEN", "RED", "RARE"]),
        ],
    },
    "Aurora Borealis": {
        "domain": "nature_animals",
        "main": ("EVENT", ["MAGNETISM", "SPACE", "GREEN"]),
        "subs": [
            ("AIR", ["COLD", "BRIGHT", "DARK"]),
            ("GAS", ["FLOW", "OPTICS", "RARE"]),
        ],
    },
    "Tornado": {
        "domain": "nature_animals",
        "main": ("EVENT", ["AIR", "SPIN", "FAST"]),
        "subs": [
            ("PLACE", ["EARTH", "LOUD", "DARK"]),
            ("PHYSICS", ["HOLLOW", "MOVE", "FAULT"]),
        ],
    },
    "Glacier": {
        "domain": "nature_animals",
        "main": ("LIQUID", ["COLD", "SOLID", "BIG"]),
        "subs": [
            ("EARTH", ["SLOW", "FLOW", "OLD"]),
            ("WATER", ["WHITE", "BLUE", "HEAVY"]),
        ],
    },
    "Coral Reef": {
        "domain": "nature_animals",
        "main": ("PLANT", ["WATER", "BIOLOGY", "SYNERGY"]),
        "subs": [
            ("ANIMAL", ["MANY", "RED", "YELLOW"]),
            ("MINERAL", ["HARD", "GROW", "PLACE"]),
        ],
    },
    "Firefly": {
        "domain": "nature_animals",
        "main": ("ANIMAL", ["BRIGHT", "DARK", "SMALL"]),
        "subs": [
            ("BIOLOGY", ["YELLOW", "SIGNAL", "FLY"]),
            ("EVENT", ["SILENT", "HOT", "MANY"]),
        ],
    },
    "Earthquake": {
        "domain": "nature_animals",
        "main": ("EVENT", ["EARTH", "FAULT", "MOVE"]),
        "subs": [
            ("MINERAL", ["SPLIT", "HEAVY", "LOUD"]),
            ("BUILDING", ["DECAY", "FAST", "BOUNDARY"]),
        ],
    },
    "Mushroom": {
        "domain": "nature_animals",
        "main": ("PLANT", ["DECAY", "DARK", "SOFT"]),
        "subs": [
            ("EARTH", ["GROW", "WATER", "ROUND"]),
            ("FOOD", ["WHITE", "RED", "COMMON"]),
        ],
    },
    "Penguin": {
        "domain": "nature_animals",
        "main": ("ANIMAL", ["COLD", "BLACK", "WHITE"]),
        "subs": [
            ("WATER", ["SINK", "FAST", "FOOD"]),
            ("FLY", ["ZERO", "MANY", "EARTH"]),
        ],
    },
    "Geyser": {
        "domain": "nature_animals",
        "main": ("LIQUID", ["HOT", "WATER", "EXPAND"]),
        "subs": [
            ("EARTH", ["FIRE", "CYCLE", "OUTSIDE"]),
            ("GAS", ["LOUD", "WHITE", "FAST"]),
        ],
    },
    "Giant Sequoia": {
        "domain": "nature_animals",
        "main": ("PLANT", ["BIG", "OLD", "EARTH"]),
        "subs": [
            ("BIOLOGY", ["GROW", "SLOW", "SOLID"]),
            ("AIR", ["GREEN", "RED", "ONE"]),
        ],
    },
    "Spider Web": {
        "domain": "nature_animals",
        "main": ("NETWORK", ["ANIMAL", "TRANSPARENT", "LIGHT"]),
        "subs": [
            ("TOOL", ["ROUND", "SHARP", "CONNECT"]),
            ("FOOD", ["BLOCK", "SILENT", "SLOW"]),
        ],
    },
    "Photosynthesis": {
        "domain": "nature_animals",
        "main": ("BIOLOGY", ["PLANT", "BRIGHT", "GROW"]),
        "subs": [
            ("GAS", ["FILTER", "AIR", "GREEN"]),
            ("FOOD", ["WATER", "MERGE", "SYNERGY"]),
        ],
    },
    # Science, Physics & Medicine (+14 -> 20)
    "Black Hole": {
        "domain": "science",
        "main": ("CELESTIAL", ["SPACE", "DARK", "HEAVY"]),
        "subs": [
            ("PHYSICS", ["SINK", "INFINITE", "BOUNDARY"]),
            ("OPTICS", ["HIDE", "TIME", "SLOW"]),
        ],
    },
    "DNA Double Helix": {
        "domain": "science",
        "main": ("BIOLOGY", ["CODE", "SPIN", "CONNECT"]),
        "subs": [
            ("MEMORY", ["GROW", "PERSON", "BEFORE"]),
            ("SCIENCE", ["SMALL", "OPPOSITE", "RULE"]),
        ],
    },
    "Vaccine": {
        "domain": "science",
        "main": ("LIQUID", ["BIOLOGY", "HEAL", "SECURITY"]),
        "subs": [
            ("SCIENCE", ["SMALL", "BEFORE", "BLOCK"]),
            ("MEMORY", ["PERSON", "FAULT", "SHARP"]),
        ],
    },
    "Nuclear Fusion": {
        "domain": "science",
        "main": ("PHYSICS", ["MERGE", "HOT", "BRIGHT"]),
        "subs": [
            ("CELESTIAL", ["FIRE", "GAS", "COMPRESS"]),
            ("ELECTRICITY", ["BIG", "NEW", "SYNERGY"]),
        ],
    },
    "Nuclear Fission": {
        "domain": "science",
        "main": ("PHYSICS", ["SPLIT", "HEAVY", "HOT"]),
        "subs": [
            ("MINERAL", ["MANY", "FAST", "ELECTRICITY"]),
            ("SECURITY", ["FAULT", "BOUNDARY", "BIG"]),
        ],
    },
    "Prism": {
        "domain": "science",
        "main": ("OBJECT", ["OPTICS", "TRANSPARENT", "SPLIT"]),
        "subs": [
            ("SIGNAL", ["WHITE", "RED", "BLUE"]),
            ("PHYSICS", ["SHARP", "SOLID", "REVEAL"]),
        ],
    },
    "Superconductor": {
        "domain": "science",
        "main": ("MINERAL", ["ELECTRICITY", "COLD", "ZERO"]),
        "subs": [
            ("MAGNETISM", ["FLOAT", "OPPOSITE", "FAST"]),
            ("PHYSICS", ["FLOW", "INFINITE", "RARE"]),
        ],
    },
    "Laser": {
        "domain": "science",
        "main": ("SIGNAL", ["OPTICS", "SHARP", "RED"]),
        "subs": [
            ("PHYSICS", ["BRIGHT", "PARALLEL", "FAST"]),
            ("TOOL", ["MEASURE", "HOT", "ONE"]),
        ],
    },
    "MRI Scanner": {
        "domain": "science",
        "main": ("MACHINE", ["MAGNETISM", "BIOLOGY", "REVEAL"]),
        "subs": [
            ("OBJECT", ["HOLLOW", "BIG", "LOUD"]),
            ("PERSON", ["INSIDE", "SEARCH", "HEAL"]),
        ],
    },
    "Periodic Table": {
        "domain": "science",
        "main": ("SCIENCE", ["MINERAL", "GAS", "RULE"]),
        "subs": [
            ("MATH", ["MANY", "PART_OF", "BOUNDARY"]),
            ("IDEA", ["PHYSICS", "LIQUID", "SOLID"]),
        ],
    },
    "Doppler Effect": {
        "domain": "science",
        "main": ("PHYSICS", ["ACOUSTICS", "MOVE", "SWITCH"]),
        "subs": [
            ("VEHICLE", ["FAST", "BEFORE", "AFTER"]),
            ("SIGNAL", ["COMPRESS", "EXPAND", "MEASURE"]),
        ],
    },
    "Schrodinger's Cat": {
        "domain": "science",
        "main": ("IDEA", ["PHYSICS", "PROBABILITY", "ANIMAL"]),
        "subs": [
            ("OBJECT", ["INSIDE", "HIDE", "BOUNDARY"]),
            ("EVENT", ["OPPOSITE", "REVEAL", "ONE"]),
        ],
    },
    "Antibiotic": {
        "domain": "science",
        "main": ("FOOD", ["BIOLOGY", "HEAL", "BLOCK"]),
        "subs": [
            ("PLANT", ["DECAY", "SMALL", "FILTER"]),
            ("PERSON", ["SECURITY", "FAST", "RARE"]),
        ],
    },
    "Fibonacci Spiral": {
        "domain": "science",
        "main": ("MATH", ["GROW", "SPIN", "CYCLE"]),
        "subs": [
            ("PLANT", ["ROUND", "BEFORE", "AFTER"]),
            ("ART", ["PART_OF", "INFINITE", "SYNERGY"]),
        ],
    },
    # Computer Science, Algorithms & Cryptography (+11 -> 16)
    "Public Key Cryptography": {
        "domain": "computer_science",
        "main": ("SECURITY", ["MATH", "OPPOSITE", "HIDE"]),
        "subs": [
            ("CODE", ["REVEAL", "ONE", "NETWORK"]),
            ("RULE", ["HASH", "HARD", "BLOCK"]),
        ],
    },
    "Binary Search": {
        "domain": "computer_science",
        "main": ("SEARCH", ["CODE", "SPLIT", "BOUNDARY"]),
        "subs": [
            ("MATH", ["ONE", "FAST", "OPPOSITE"]),
            ("MEMORY", ["SOLID", "BEFORE", "AFTER"]),
        ],
    },
    "Garbage Collector": {
        "domain": "computer_science",
        "main": ("CODE", ["MEMORY", "DECAY", "FILTER"]),
        "subs": [
            ("MACHINE", ["SEARCH", "CYCLE", "HEAL"]),
            ("OBJECT", ["ZERO", "OUTSIDE", "STORE"]),
        ],
    },
    "Deadlock": {
        "domain": "computer_science",
        "main": ("FAULT", ["PARALLEL", "BLOCK", "CYCLE"]),
        "subs": [
            ("CODE", ["SLOW", "ZERO", "MOVE"]),
            ("RULE", ["INSIDE", "OPPOSITE", "BOUNDARY"]),
        ],
    },
    "Blockchain": {
        "domain": "computer_science",
        "main": ("NETWORK", ["HASH", "CONNECT", "STORE"]),
        "subs": [
            ("SECURITY", ["BEFORE", "AFTER", "SOLID"]),
            ("RULE", ["MANY", "REVEAL", "DIGITAL"]),
        ],
    },
    "Huffman Coding": {
        "domain": "computer_science",
        "main": ("CODE", ["COMPRESS", "LANGUAGE", "SMALL"]),
        "subs": [
            ("PROBABILITY", ["COMMON", "RARE", "SPLIT"]),
            ("SIGNAL", ["FAST", "ZERO", "ONE"]),
        ],
    },
    "Hash Table": {
        "domain": "computer_science",
        "main": ("MEMORY", ["HASH", "STORE", "FAST"]),
        "subs": [
            ("CODE", ["ONE", "SEARCH", "ROUTE"]),
            ("OBJECT", ["MANY", "PART_OF", "DIGITAL"]),
        ],
    },
    "Dijkstra's Algorithm": {
        "domain": "computer_science",
        "main": ("CODE", ["ROUTE", "NETWORK", "MEASURE"]),
        "subs": [
            ("MATH", ["SEARCH", "CONNECT", "SMALL"]),
            ("PLACE", ["BEFORE", "AFTER", "FAST"]),
        ],
    },
    "Git Version Control": {
        "domain": "computer_science",
        "main": ("TOOL", ["CODE", "HISTORY", "MERGE"]),
        "subs": [
            ("MEMORY", ["SPLIT", "BEFORE", "AFTER"]),
            ("PERSON", ["MANY", "SYNERGY", "STORE"]),
        ],
    },
    "Zero-Knowledge Proof": {
        "domain": "computer_science",
        "main": ("SECURITY", ["PROBABILITY", "ZERO", "REVEAL"]),
        "subs": [
            ("MATH", ["HIDE", "IDEA", "ONE"]),
            ("SIGNAL", ["CYCLE", "CONNECT", "RULE"]),
        ],
    },
    "MapReduce": {
        "domain": "computer_science",
        "main": ("PARALLEL", ["SPLIT", "COMPUTE", "MERGE"]),
        "subs": [
            ("NETWORK", ["MANY", "BIG", "MEMORY"]),
            ("CODE", ["ROUTE", "COMPRESS", "FAST"]),
        ],
    },
    # PSC & Computer Architecture (+8 -> 11)
    "Tesla M40 GPU": {
        "domain": "psc_hardware",
        "main": ("HARDWARE", ["PARALLEL", "BIG", "SILENT"]),
        "subs": [
            ("CHIP", ["COMPUTE", "MEMORY", "HOT"]),
            ("MATH", ["COMPRESS", "GREEN", "FAST"]),
        ],
    },
    "NVMe Card Vault": {
        "domain": "psc_hardware",
        "main": ("HARDWARE", ["STORE", "FAST", "SOLID"]),
        "subs": [
            ("MEMORY", ["MANY", "PART_OF", "SEARCH"]),
            ("ELECTRICITY", ["CHIP", "SILENT", "ROUTE"]),
        ],
    },
    "False Sharing": {
        "domain": "psc_hardware",
        "main": ("FAULT", ["MEMORY", "PARALLEL", "SLOW"]),
        "subs": [
            ("HARDWARE", ["CHIP", "INSIDE", "BOUNDARY"]),
            ("SIGNAL", ["SWITCH", "OPPOSITE", "MANY"]),
        ],
    },
    "Systolic Array": {
        "domain": "psc_hardware",
        "main": ("HARDWARE", ["CYCLE", "FLOW", "PARALLEL"]),
        "subs": [
            ("CHIP", ["MATH", "CONNECT", "COMPUTE"]),
            ("TIME", ["ONE", "AFTER", "SYNERGY"]),
        ],
    },
    "Watchdog Timer": {
        "domain": "psc_hardware",
        "main": ("HARDWARE", ["TIME", "FAULT", "HEAL"]),
        "subs": [
            ("SIGNAL", ["CYCLE", "ZERO", "SWITCH"]),
            ("SECURITY", ["MEASURE", "BOUNDARY", "MACHINE"]),
        ],
    },
    "Heat Sink": {
        "domain": "psc_hardware",
        "main": ("OBJECT", ["HOT", "COLD", "HARDWARE"]),
        "subs": [
            ("MINERAL", ["AIR", "FLOW", "EXPAND"]),
            ("CHIP", ["PART_OF", "MANY", "FLAT"]),
        ],
    },
    "Thunderbolt Cable": {
        "domain": "psc_hardware",
        "main": ("OBJECT", ["CONNECT", "ELECTRICITY", "FAST"]),
        "subs": [
            ("HARDWARE", ["SIGNAL", "PARALLEL", "FLOW"]),
            ("OPTICS", ["SMALL", "LIGHT", "BLACK"]),
        ],
    },
    "Icarus ASIC": {
        "domain": "psc_hardware",
        "main": ("CHIP", ["HASH", "SOLID", "ELECTRICITY"]),
        "subs": [
            ("HARDWARE", ["FILTER", "ONE", "FAST"]),
            ("MACHINE", ["SMALL", "SILENT", "SEARCH"]),
        ],
    },
    # Culture, History, Arts & Space (12)
    "Rosetta Stone": {
        "domain": "culture_history_space",
        "main": ("MINERAL", ["LANGUAGE", "HISTORY", "REVEAL"]),
        "subs": [
            ("STORY", ["OLD", "BLACK", "HARD"]),
            ("RULE", ["MERGE", "SEARCH", "ART"]),
        ],
    },
    "Trojan Horse": {
        "domain": "culture_history_space",
        "main": ("OBJECT", ["HIDE", "INSIDE", "HISTORY"]),
        "subs": [
            ("ANIMAL", ["BIG", "HOLLOW", "BUILDING"]),
            ("SECURITY", ["FAULT", "PERSON", "MANY"]),
        ],
    },
    "Chess": {
        "domain": "culture_history_space",
        "main": ("GAME", ["BLACK", "WHITE", "RULE"]),
        "subs": [
            ("IDEA", ["MATH", "BEFORE", "AFTER"]),
            ("PERSON", ["OPPOSITE", "SILENT", "OLD"]),
        ],
    },
    "Origami": {
        "domain": "culture_history_space",
        "main": ("ART", ["FLAT", "ANIMAL", "SMALL"]),
        "subs": [
            ("OBJECT", ["LIGHT", "WHITE", "SWITCH"]),
            ("RULE", ["SHARP", "ZERO", "SPLIT"]),
        ],
    },
    "Morse Code": {
        "domain": "culture_history_space",
        "main": ("LANGUAGE", ["SIGNAL", "SMALL", "BIG"]),
        "subs": [
            ("ELECTRICITY", ["ACOUSTICS", "BRIGHT", "FAST"]),
            ("HISTORY", ["ONE", "ZERO", "CONNECT"]),
        ],
    },
    "Voyager Golden Record": {
        "domain": "culture_history_space",
        "main": ("OBJECT", ["SPACE", "MUSIC", "ROUND"]),
        "subs": [
            ("STORY", ["EARTH", "PERSON", "INFINITE"]),
            ("MINERAL", ["YELLOW", "OLD", "SIGNAL"]),
        ],
    },
    "Braille": {
        "domain": "culture_history_space",
        "main": ("LANGUAGE", ["HARD", "SMALL", "DARK"]),
        "subs": [
            ("PERSON", ["OPTICS", "ZERO", "REVEAL"]),
            ("STORY", ["FLAT", "MANY", "CONNECT"]),
        ],
    },
    "Rubik's Cube": {
        "domain": "culture_history_space",
        "main": ("GAME", ["SPIN", "RED", "BLUE"]),
        "subs": [
            ("OBJECT", ["SMALL", "HARD", "GREEN"]),
            ("MATH", ["YELLOW", "MANY", "SEARCH"]),
        ],
    },
    "Great Wall of China": {
        "domain": "culture_history_space",
        "main": ("BUILDING", ["BOUNDARY", "EARTH", "BIG"]),
        "subs": [
            ("HISTORY", ["SECURITY", "BLOCK", "OLD"]),
            ("MINERAL", ["HARD", "INFINITE", "PLACE"]),
        ],
    },
    "Printing Press": {
        "domain": "culture_history_space",
        "main": ("MACHINE", ["STORY", "MANY", "FAST"]),
        "subs": [
            ("HISTORY", ["LANGUAGE", "BLACK", "WHITE"]),
            ("TOOL", ["COMPRESS", "FLAT", "IDEA"]),
        ],
    },
    "International Space Station": {
        "domain": "culture_history_space",
        "main": ("BUILDING", ["SPACE", "SCIENCE", "CYCLE"]),
        "subs": [
            ("PERSON", ["FLOAT", "INSIDE", "SYNERGY"]),
            ("VEHICLE", ["EARTH", "OUTSIDE", "PART_OF"]),
        ],
    },
    "Symphony Orchestra": {
        "domain": "culture_history_space",
        "main": ("MUSIC", ["MANY", "PERSON", "SYNERGY"]),
        "subs": [
            ("ACOUSTICS", ["BIG", "LOUD", "SOFT"]),
            ("ART", ["BUILDING", "TOOL", "RULE"]),
        ],
    },
    # ---- Expansion pack v3 (PSC-96: 50 Tabletop Easy / Hard / Challenge Words & Phrases -> 150 total) ----
    # Note: Includes publicly documented rulebook walkthrough examples (Eiffel Tower, Milk, Cow, Book,
    # Neil Armstrong, Leonardo DiCaprio, Moving Mountains, Men in Black) plus original 3-tier words,
    # titles, and idioms; the full 990-item commercial deck (Repos Production) is not copied verbatim.
    # Group A: tabletop_easy (15 Rulebook & Everyday Concrete Words)
    "Milk": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("LIQUID", ["WHITE", "FOOD", "COLD"]),
        "subs": [
            ("ANIMAL", ["GROW", "SMALL", "COMMON"]),
            ("BIOLOGY", ["SOFT", "INSIDE", "STORE"]),
        ],
    },
    "Eiffel Tower": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("BUILDING", ["MINERAL", "BIG", "ARCHITECTURE"]),
        "subs": [
            ("PLACE", ["BLUE", "WHITE", "RED"]),
            ("OPTICS", ["BRIGHT", "SHARP", "HISTORY"]),
        ],
    },
    "Toothbrush": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("TOOL", ["PERSON", "WHITE", "WATER"]),
        "subs": [
            ("OBJECT", ["SMALL", "SHARP", "MANY"]),
            ("BIOLOGY", ["HEAL", "CYCLE", "BEFORE"]),
        ],
    },
    "Guitar": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("OBJECT", ["MUSIC", "ACOUSTICS", "HOLLOW"]),
        "subs": [
            ("TOOL", ["PERSON", "MANY", "CONNECT"]),
            ("ART", ["LOUD", "SOFT", "MOVE"]),
        ],
    },
    "Camera": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("MACHINE", ["OPTICS", "ART", "MEMORY"]),
        "subs": [
            ("OBJECT", ["SMALL", "BLACK", "ROUND"]),
            ("EVENT", ["BRIGHT", "FAST", "STORE"]),
        ],
    },
    "Cow": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("ANIMAL", ["BIG", "BLACK", "WHITE"]),
        "subs": [
            ("PLANT", ["GREEN", "FOOD", "EARTH"]),
            ("LIQUID", ["WHITE", "STORE", "SLOW"]),
        ],
    },
    "Book": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("OBJECT", ["STORY", "LANGUAGE", "FLAT"]),
        "subs": [
            ("PLANT", ["WHITE", "BLACK", "MANY"]),
            ("PERSON", ["MEMORY", "IDEA", "REVEAL"]),
        ],
    },
    "Hospital": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("BUILDING", ["HEAL", "PERSON", "SCIENCE"]),
        "subs": [
            ("OBJECT", ["WHITE", "RED", "MANY"]),
            ("EVENT", ["FAULT", "FAST", "SECURITY"]),
        ],
    },
    "Beach": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("PLACE", ["WATER", "MINERAL", "HOT"]),
        "subs": [
            ("CELESTIAL", ["BRIGHT", "YELLOW", "AIR"]),
            ("EVENT", ["FLOAT", "FLOW", "SOFT"]),
        ],
    },
    "Scissors": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("TOOL", ["SHARP", "SPLIT", "MINERAL"]),
        "subs": [
            ("OBJECT", ["SMALL", "OPPOSITE", "CONNECT"]),
            ("PERSON", ["MOVE", "SWITCH", "FLAT"]),
        ],
    },
    "Umbrella": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("OBJECT", ["WATER", "BLOCK", "ROUND"]),
        "subs": [
            ("AIR", ["OUTSIDE", "EXPAND", "COMPRESS"]),
            ("PERSON", ["PART_OF", "LIGHT", "DARK"]),
        ],
    },
    "Candle": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("OBJECT", ["FIRE", "BRIGHT", "SMALL"]),
        "subs": [
            ("SOLID", ["HOT", "LIQUID", "DECAY"]),
            ("TIME", ["SLOW", "DARK", "SOFT"]),
        ],
    },
    "Mirror": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("OBJECT", ["OPTICS", "FLAT", "REVEAL"]),
        "subs": [
            ("PERSON", ["OPPOSITE", "BRIGHT", "TRANSPARENT"]),
            ("MINERAL", ["HARD", "SHARP", "WHITE"]),
        ],
    },
    "Popcorn": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("FOOD", ["HOT", "EXPAND", "WHITE"]),
        "subs": [
            ("PLANT", ["YELLOW", "SMALL", "FIRE"]),
            ("EVENT", ["LOUD", "FAST", "STORY"]),
        ],
    },
    "Snowman": {
        "domain": "tabletop_easy",
        "tier": "easy",
        "main": ("OBJECT", ["PERSON", "COLD", "WHITE"]),
        "subs": [
            ("WATER", ["SOLID", "ROUND", "MANY"]),
            ("CELESTIAL", ["BRIGHT", "HOT", "DECAY"]),
        ],
    },
    # Group B: tabletop_hard (17 Personalities, Movies, Books & Compound Words)
    "Neil Armstrong": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("PERSON", ["SPACE", "CELESTIAL", "ONE"]),
        "subs": [
            ("VEHICLE", ["FLY", "FAST", "FIRE"]),
            ("HISTORY", ["MOVE", "WHITE", "RARE"]),
        ],
    },
    "Leonardo DiCaprio": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("PERSON", ["STORY", "ART", "RARE"]),
        "subs": [
            ("VEHICLE", ["WATER", "SINK", "COLD"]),
            ("OBJECT", ["YELLOW", "ONE", "AFTER"]),
        ],
    },
    "Sherlock Holmes": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("PERSON", ["SEARCH", "STORY", "IDEA"]),
        "subs": [
            ("TOOL", ["OPTICS", "SMALL", "REVEAL"]),
            ("EVENT", ["FAULT", "HIDE", "RULE"]),
        ],
    },
    "Jurassic Park": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("STORY", ["ANIMAL", "BIG", "OLD"]),
        "subs": [
            ("BIOLOGY", ["CODE", "GROW", "SCIENCE"]),
            ("PLACE", ["BOUNDARY", "FAULT", "ELECTRICITY"]),
        ],
    },
    "Star Wars": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("STORY", ["SPACE", "CELESTIAL", "OPPOSITE"]),
        "subs": [
            ("TOOL", ["OPTICS", "BRIGHT", "SHARP"]),
            ("MACHINE", ["FLY", "DARK", "RED"]),
        ],
    },
    "Mona Lisa": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("ART", ["PERSON", "OLD", "RARE"]),
        "subs": [
            ("OPTICS", ["HIDE", "SOFT", "SMALL"]),
            ("BUILDING", ["SECURITY", "TRANSPARENT", "HISTORY"]),
        ],
    },
    "Vampire": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("PERSON", ["DARK", "RED", "LIQUID"]),
        "subs": [
            ("ANIMAL", ["FLY", "BLACK", "SHARP"]),
            ("CELESTIAL", ["BRIGHT", "DECAY", "INFINITE"]),
        ],
    },
    "Sleeping Beauty": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("STORY", ["PERSON", "SLOW", "TIME"]),
        "subs": [
            ("OBJECT", ["SHARP", "RED", "FAULT"]),
            ("PLANT", ["GROW", "BOUNDARY", "HEAL"]),
        ],
    },
    "Roller Coaster": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("VEHICLE", ["FAST", "CYCLE", "LOUD"]),
        "subs": [
            ("ARCHITECTURE", ["BIG", "SPIN", "SINK"]),
            ("PERSON", ["MANY", "GAME", "PHYSICS"]),
        ],
    },
    "First Aid Kit": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("OBJECT", ["HEAL", "RED", "WHITE"]),
        "subs": [
            ("TOOL", ["INSIDE", "SMALL", "MANY"]),
            ("EVENT", ["FAULT", "BEFORE", "FAST"]),
        ],
    },
    "Time Travel": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("IDEA", ["TIME", "MOVE", "SCIENCE"]),
        "subs": [
            ("MACHINE", ["BEFORE", "AFTER", "FAST"]),
            ("PHYSICS", ["CYCLE", "SWITCH", "RARE"]),
        ],
    },
    "Superman": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("PERSON", ["FLY", "FAST", "HEAVY"]),
        "subs": [
            ("CELESTIAL", ["OUTSIDE", "RED", "BLUE"]),
            ("MINERAL", ["GREEN", "FAULT", "DECAY"]),
        ],
    },
    "Harry Potter": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("PERSON", ["STORY", "SMALL", "RARE"]),
        "subs": [
            ("TOOL", ["SHARP", "ELECTRICITY", "BRIGHT"]),
            ("BUILDING", ["OLD", "GAME", "FLY"]),
        ],
    },
    "The Lord of the Rings": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("STORY", ["OBJECT", "ROUND", "YELLOW"]),
        "subs": [
            ("PERSON", ["SMALL", "MOVE", "MANY"]),
            ("PLACE", ["FIRE", "EARTH", "DECAY"]),
        ],
    },
    "Alice in Wonderland": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("STORY", ["PERSON", "SMALL", "BIG"]),
        "subs": [
            ("ANIMAL", ["WHITE", "TIME", "FAST"]),
            ("GAME", ["RED", "BLACK", "RULE"]),
        ],
    },
    "Men in Black": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("STORY", ["PERSON", "BLACK", "SECURITY"]),
        "subs": [
            ("CELESTIAL", ["ANIMAL", "HIDE", "MANY"]),
            ("TOOL", ["OPTICS", "BRIGHT", "MEMORY"]),
        ],
    },
    "Frankenstein": {
        "domain": "tabletop_hard",
        "tier": "hard",
        "main": ("STORY", ["PERSON", "ELECTRICITY", "SCIENCE"]),
        "subs": [
            ("BIOLOGY", ["PART_OF", "MERGE", "GROW"]),
            ("EVENT", ["DARK", "LOUD", "FAULT"]),
        ],
    },
    # Group C: tabletop_challenge (18 Official & Classic Challenge Idioms & Phrases)
    "Moving Mountains": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["EARTH", "BIG", "MOVE"]),
        "subs": [
            ("PERSON", ["HEAVY", "HARD", "RARE"]),
            ("IDEA", ["BOUNDARY", "EXPAND", "ONE"]),
        ],
    },
    "Needle in a Haystack": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["SEARCH", "SMALL", "RARE"]),
        "subs": [
            ("OBJECT", ["SHARP", "MINERAL", "ONE"]),
            ("PLANT", ["YELLOW", "MANY", "BIG"]),
        ],
    },
    "Walking on Air": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["PERSON", "AIR", "FLOAT"]),
        "subs": [
            ("IDEA", ["LIGHT", "BRIGHT", "SYNERGY"]),
            ("MOVE", ["OUTSIDE", "SOFT", "FLY"]),
        ],
    },
    "Butterfly Effect": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("IDEA", ["ANIMAL", "SMALL", "FLY"]),
        "subs": [
            ("EVENT", ["AIR", "BIG", "AFTER"]),
            ("PHYSICS", ["PROBABILITY", "EXPAND", "CONNECT"]),
        ],
    },
    "Deja Vu": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("IDEA", ["MEMORY", "TIME", "CYCLE"]),
        "subs": [
            ("PERSON", ["BEFORE", "ONE", "RARE"]),
            ("SIGNAL", ["INSIDE", "REVEAL", "OPPOSITE"]),
        ],
    },
    "Break the Ice": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["WATER", "SOLID", "SPLIT"]),
        "subs": [
            ("PERSON", ["CONNECT", "BEFORE", "ACOUSTICS"]),
            ("EVENT", ["COLD", "HOT", "SYNERGY"]),
        ],
    },
    "Tip of the Iceberg": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["WATER", "COLD", "SMALL"]),
        "subs": [
            ("OBJECT", ["BIG", "INSIDE", "HIDE"]),
            ("PART_OF", ["OUTSIDE", "WHITE", "REVEAL"]),
        ],
    },
    "Once in a Blue Moon": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["CELESTIAL", "BLUE", "RARE"]),
        "subs": [
            ("TIME", ["ONE", "SLOW", "CYCLE"]),
            ("SPACE", ["DARK", "ROUND", "PROBABILITY"]),
        ],
    },
    "Time Flies": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["TIME", "FLY", "FAST"]),
        "subs": [
            ("ANIMAL", ["AIR", "MOVE", "BEFORE"]),
            ("AFTER", ["SMALL", "CYCLE", "SILENT"]),
        ],
    },
    "Light at the End of the Tunnel": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["BRIGHT", "HOLLOW", "AFTER"]),
        "subs": [
            ("PLACE", ["DARK", "EARTH", "INSIDE"]),
            ("MOVE", ["OUTSIDE", "HEAL", "ONE"]),
        ],
    },
    "A Drop in the Ocean": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["LIQUID", "SMALL", "ONE"]),
        "subs": [
            ("WATER", ["BIG", "INFINITE", "MANY"]),
            ("PART_OF", ["ZERO", "MEASURE", "BLUE"]),
        ],
    },
    "Cry Over Spilt Milk": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["LIQUID", "WHITE", "FAULT"]),
        "subs": [
            ("TIME", ["AFTER", "ZERO", "HEAL"]),
            ("PERSON", ["WATER", "SINK", "SLOW"]),
        ],
    },
    "Achilles' Heel": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["PERSON", "PART_OF", "FAULT"]),
        "subs": [
            ("HISTORY", ["SECURITY", "HARD", "ONE"]),
            ("OBJECT", ["SMALL", "SHARP", "DECAY"]),
        ],
    },
    "Pandora's Box": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("STORY", ["OBJECT", "REVEAL", "FAULT"]),
        "subs": [
            ("RULE", ["BLOCK", "INSIDE", "MANY"]),
            ("IDEA", ["ONE", "HEAL", "BRIGHT"]),
        ],
    },
    "Catch-22": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["RULE", "OPPOSITE", "CYCLE"]),
        "subs": [
            ("IDEA", ["BLOCK", "INSIDE", "BOUNDARY"]),
            ("MATH", ["ZERO", "MOVE", "FAULT"]),
        ],
    },
    "Global Warming": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("EVENT", ["EARTH", "HOT", "EXPAND"]),
        "subs": [
            ("GAS", ["AIR", "BLOCK", "MANY"]),
            ("WATER", ["COLD", "DECAY", "FLOW"]),
        ],
    },
    "Storm in a Teacup": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["EVENT", "SMALL", "LOUD"]),
        "subs": [
            ("OBJECT", ["LIQUID", "HOT", "HOLLOW"]),
            ("AIR", ["WATER", "SPIN", "ZERO"]),
        ],
    },
    "Piece of Cake": {
        "domain": "tabletop_challenge",
        "tier": "challenge",
        "main": ("LANGUAGE", ["FOOD", "PART_OF", "SOFT"]),
        "subs": [
            ("RULE", ["LIGHT", "FAST", "COMMON"]),
            ("OBJECT", ["SMALL", "RED", "ONE"]),
        ],
    },
}

_EASY_NATURE = {
    "Octopus", "Chameleon", "Bat", "Firefly", "Mushroom",
    "Penguin", "Coral Reef", "Spider Web", "Tornado", "Glacier",
}
_CHALLENGE_SCIENCE = {
    "Active Noise Cancellation", "Superconductor", "Doppler Effect",
    "Schrodinger's Cat", "Fibonacci Spiral",
}


CONCEPT_CARDS: List[Dict] = []
DECODER_KB: Dict[str, List[Tuple[str, float]]] = {}
LEXICON_990_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
    "data",
    "psc_96_lexicon_990.json",
)


def _load_extended_lexicon_if_present() -> None:
    if not os.path.exists(LEXICON_990_PATH):
        return
    try:
        with open(LEXICON_990_PATH, encoding="utf-8") as f:
            data = json.load(f)
        lex = data.get("lexicon", {})
        for name, ent in lex.items():
            CONCEPT_LEXICON[name] = {
                "domain": ent["domain"],
                "tier": ent.get("tier", "hard"),
                "card": ent.get("card"),
                "main": (ent["main"][0], list(ent["main"][1])),
                "subs": [(s[0], list(s[1])) for s in ent.get("subs", [])],
            }
        kb = data.get("decoder_kb", {})
        if kb:
            DECODER_KB.clear()
            for name, pairs in kb.items():
                DECODER_KB[name] = [(str(ic), float(w)) for ic, w in pairs]
        cards = data.get("cards", [])
        if cards:
            CONCEPT_CARDS.clear()
            CONCEPT_CARDS.extend(cards)
    except Exception:
        pass


_load_extended_lexicon_if_present()


def get_concept_tier(name: str, entry: Dict = None) -> str:
    """Returns Concept card difficulty tier ('easy', 'hard', or 'challenge')."""
    ent = entry or CONCEPT_LEXICON[name]
    if "tier" in ent:
        return ent["tier"]
    dom = ent["domain"]
    if dom in ("tabletop_easy", "classic_concept") or name in _EASY_NATURE:
        return "easy"
    if dom in ("tabletop_challenge", "computer_science", "psc_hardware") or name in _CHALLENGE_SCIENCE:
        return "challenge"
    return "hard"


def draw_tabletop_card(seed: Optional[int] = None, party_only: bool = False,
                       card_id: Optional[int] = None) -> Dict:
    """Draws one of the 110 unthemed 9-choice Concept cards (3 Easy, 3 Hard, 3 Challenge)."""
    rng = random.Random(seed)
    if CONCEPT_CARDS and not party_only:
        if card_id is not None and 1 <= card_id <= len(CONCEPT_CARDS):
            return dict(CONCEPT_CARDS[card_id - 1])
        return dict(rng.choice(CONCEPT_CARDS))
    out: Dict = {"id": card_id or 0, "easy": [], "hard": [], "challenge": []}
    for tier in ("easy", "hard", "challenge"):
        pool = [
            n for n, e in sorted(CONCEPT_LEXICON.items())
            if get_concept_tier(n, e) == tier and (not party_only or e["domain"].startswith("tabletop_"))
        ]
        out[tier] = rng.sample(pool, min(3, len(pool)))
    return out


_KEYWORD_ICON_HINTS: List[Tuple[str, str]] = [
    ("water", "WATER"), ("sea", "WATER"), ("ocean", "WATER"), ("river", "WATER"), ("rain", "WATER"), ("ice", "COLD"),
    ("fire", "FIRE"), ("flame", "FIRE"), ("burn", "FIRE"), ("sun", "CELESTIAL"), ("star", "CELESTIAL"), ("moon", "CELESTIAL"),
    ("space", "SPACE"), ("planet", "SPACE"), ("sky", "AIR"), ("wind", "AIR"), ("air", "AIR"), ("fly", "FLY"), ("bird", "FLY"),
    ("dog", "ANIMAL"), ("cat", "ANIMAL"), ("wolf", "ANIMAL"), ("horse", "ANIMAL"), ("fish", "ANIMAL"), ("bear", "ANIMAL"),
    ("tree", "PLANT"), ("flower", "PLANT"), ("leaf", "PLANT"), ("seed", "PLANT"), ("garden", "PLANT"),
    ("king", "PERSON"), ("queen", "PERSON"), ("doctor", "PERSON"), ("man", "PERSON"), ("woman", "PERSON"),
    ("car", "VEHICLE"), ("ship", "VEHICLE"), ("boat", "VEHICLE"), ("train", "VEHICLE"), ("plane", "VEHICLE"),
    ("house", "BUILDING"), ("tower", "BUILDING"), ("castle", "BUILDING"), ("wall", "BUILDING"), ("bridge", "BUILDING"),
    ("book", "STORY"), ("story", "STORY"), ("song", "MUSIC"), ("music", "MUSIC"), ("game", "GAME"), ("art", "ART"),
    ("code", "CODE"), ("chip", "CHIP"), ("network", "NETWORK"), ("memory", "MEMORY"), ("math", "MATH"),
    ("time", "TIME"), ("clock", "TIME"), ("old", "OLD"), ("ancient", "HISTORY"), ("war", "HISTORY"),
    ("gold", "YELLOW"), ("red", "RED"), ("blue", "BLUE"), ("green", "GREEN"), ("black", "BLACK"), ("white", "WHITE"),
    ("big", "BIG"), ("giant", "BIG"), ("small", "SMALL"), ("tiny", "SMALL"), ("fast", "FAST"), ("slow", "SLOW"),
]


def auto_encode_custom_phrase(phrase: str, tier: str = "hard") -> Dict:
    """Deterministically maps any user-supplied word or phrase onto the 118-icon board."""
    low = phrase.lower()
    words = re.findall(r"[a-z0-9]+", low)
    matched: List[str] = []
    for kw, ic in _KEYWORD_ICON_HINTS:
        if kw in words or kw in low:
            if ic not in matched:
                matched.append(ic)
    # Deterministic FNV-1a hash fallback across categories so every custom phrase gets a unique 12-icon packet
    h = 2166136261
    for ch in phrase.encode("utf-8"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF

    cats = ["ENTITY_TYPE", "ATTRIBUTES", "ACTIONS_PROCESSES", "DOMAINS_CONTEXT", "RELATIONS_STATES"]
    def pick_from(cat: str, salt: int, used: Set[str]) -> str:
        arr = ICON_BOARD[cat]
        idx = ((h >> (salt % 17)) + salt * 37) % len(arr)
        for step in range(len(arr)):
            cand = arr[(idx + step) % len(arr)]
            if cand not in used:
                used.add(cand)
                return cand
        return arr[idx]

    used_icons: Set[str] = set(matched[:6])
    default_head = "LANGUAGE" if (" " in phrase.strip() and len(words) >= 3) else "OBJECT"
    m_head = matched[0] if matched else pick_from("ENTITY_TYPE", 1, used_icons) if tier != "challenge" else default_head
    used_icons.add(m_head)
    m_mods = [x for x in matched[1:4]]
    while len(m_mods) < 3:
        m_mods.append(pick_from(cats[(len(m_mods) + 1) % len(cats)], 2 + len(m_mods), used_icons))

    s1_head = pick_from("ACTIONS_PROCESSES", 7, used_icons)
    s1_mods = [pick_from(cats[(j + 3) % len(cats)], 11 + j, used_icons) for j in range(3)]
    s2_head = pick_from("DOMAINS_CONTEXT", 19, used_icons)
    s2_mods = [pick_from(cats[(j + 2) % len(cats)], 23 + j, used_icons) for j in range(3)]
    return {
        "domain": "custom_imported",
        "tier": tier,
        "main": (m_head, m_mods[:3]),
        "subs": [(s1_head, s1_mods), (s2_head, s2_mods)],
    }


def auto_decoder_kb_for_phrase(phrase: str, tier: str = "hard") -> List[Tuple[str, float]]:
    """
    Builds an INDEPENDENT flat Decoder trait vector for custom phrases using a separate
    'decoder::' hash seed — never reading the Encoder's `auto_encode_custom_phrase` slots.
    """
    low = phrase.lower()
    words = re.findall(r"[a-z0-9]+", low)
    matched: List[str] = []
    for kw, ic in _KEYWORD_ICON_HINTS:
        if kw in words or kw in low:
            if ic not in matched:
                matched.append(ic)
    h = 2166136261
    for ch in ("decoder::" + phrase).encode("utf-8"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF

    cats = ["ENTITY_TYPE", "ATTRIBUTES", "ACTIONS_PROCESSES", "DOMAINS_CONTEXT", "RELATIONS_STATES"]
    used: Set[str] = set()
    traits: Dict[str, float] = {}

    def pick_from(cat: str, salt: int) -> str:
        arr = ICON_BOARD[cat]
        idx = ((h >> (salt % 17)) + salt * 41) % len(arr)
        for step in range(len(arr)):
            cand = arr[(idx + step) % len(arr)]
            if cand not in used:
                used.add(cand)
                return cand
        return arr[idx]

    p_head = matched[0] if matched else pick_from("ENTITY_TYPE", 3)
    used.add(p_head)
    traits[p_head] = 2.5
    for m in matched[1:5]:
        used.add(m)
        traits[m] = 1.45
    for j in range(5):
        ic = pick_from(cats[(j + 2) % len(cats)], 13 + j * 5)
        if ic not in traits:
            traits[ic] = 1.1
    return [(k, round(v, 2)) for k, v in sorted(traits.items())]


# ==============================================================================
# 3. FRONTIC PROTOCOL SERIALIZER & ZERO-SPEECH CHANNEL GUARD
# ==============================================================================
class ChannelViolationError(ValueError):
    """Raised if an agent attempts to leak raw English words outside the icon board."""


def validate_icon_packet(packet: Dict) -> None:
    """Strictly enforces that ONLY valid ICON_BOARD tokens cross the channel."""
    main_icon, main_mods = packet["main"]
    if main_icon not in ALL_ICONS:
        raise ChannelViolationError(f"Illegal main icon outside board: {main_icon!r}")
    for m in main_mods:
        if m not in ALL_ICONS:
            raise ChannelViolationError(f"Illegal main modifier outside board: {m!r}")
    for sub_icon, sub_mods in packet.get("subs", []):
        if sub_icon not in ALL_ICONS:
            raise ChannelViolationError(f"Illegal sub icon outside board: {sub_icon!r}")
        for m in sub_mods:
            if m not in ALL_ICONS:
                raise ChannelViolationError(f"Illegal sub modifier outside board: {m!r}")


def serialize_frontic_packet(packet: Dict) -> str:
    """
    Serializes a Concept icon packet into compact Frontic symbolic grammar:
      ?MAIN_ICON[mod1,mod2] | !1:SUB1[mod1,mod2] | !2:SUB2[mod1,mod2]
    """
    validate_icon_packet(packet)
    main_icon, main_mods = packet["main"]
    parts = [f"?{main_icon}[{','.join(main_mods)}]"]
    for idx, (sub_icon, sub_mods) in enumerate(packet.get("subs", []), start=1):
        parts.append(f"!{idx}:{sub_icon}[{','.join(sub_mods)}]")
    return " | ".join(parts)


def parse_frontic_packet(wire_text: str) -> Dict:
    """Parses a Frontic wire string back into structured main/sub icon tuples."""
    segments = [seg.strip() for seg in wire_text.split("|") if seg.strip()]
    if not segments or not segments[0].startswith("?"):
        raise ChannelViolationError(f"Missing '?' main concept header in: {wire_text!r}")

    m_main = re.fullmatch(r"\?([A-Z_]+)\[([A-Z_,]*)\]", segments[0])
    if not m_main:
        raise ChannelViolationError(f"Malformed Frontic main segment: {segments[0]!r}")
    main_icon = m_main.group(1)
    main_mods = [x for x in m_main.group(2).split(",") if x]

    subs = []
    for seg in segments[1:]:
        m_sub = re.fullmatch(r"!\d+:([A-Z_]+)\[([A-Z_,]*)\]", seg)
        if not m_sub:
            raise ChannelViolationError(f"Malformed Frontic sub segment: {seg!r}")
        subs.append((m_sub.group(1), [x for x in m_sub.group(2).split(",") if x]))

    packet = {"main": (main_icon, main_mods), "subs": subs}
    validate_icon_packet(packet)
    return packet


# ==============================================================================
# 4. POLYLITHIC AI DECK PROFILES (10 SELECTABLE AIs FROM PORT 9090 COCKPIT)
# ==============================================================================
POLYLITHIC_AIS: List[Dict] = [
    {
        "id": "omniverse_fused",
        "label": "👑 psc-omniverse-fused-swarm (Model-of-Models • Full 68GB PSC Fabric)",
        "short": "👑 Omniverse Fused Swarm",
        "hardware": "68.0 GB Pooled VRAM • 488 CPU Thr • 5 Buses",
        "description": "Flagship Model-of-Models fusing ROG Hub, GMKtec, and T2 Mac across the global 3.74M+ card pool with full-width clues and balanced multi-domain decoding.",
        "max_mods": 3,
        "max_subs": 2,
        "emphasis_cat": None,
        "temp": 0.12,
        "quant_bits": 0,
        "cat_bias": {"ENTITY_TYPE": 1.0, "ATTRIBUTES": 1.0, "ACTIONS_PROCESSES": 1.0, "DOMAINS_CONTEXT": 1.0, "RELATIONS_STATES": 1.0},
    },
    {
        "id": "rtx_cards",
        "label": "⚡ psc-rtx-cuda-fused-gemv (RTX 3060 CUDA • 5,120 Cards)",
        "short": "⚡ RTX 3060 CUDA GEMV",
        "hardware": "NVIDIA RTX 3060 12GB GDDR6 • 5,120 Cards",
        "description": "Low-latency CUDA micro-card engine: emits compact, terse clues (max 2 modifiers/slot) and decodes with a sharp greedy temperature (T=0.09).",
        "max_mods": 2,
        "max_subs": 2,
        "emphasis_cat": "ENTITY_TYPE",
        "temp": 0.09,
        "quant_bits": 0,
        "cat_bias": {"ENTITY_TYPE": 1.15, "ATTRIBUTES": 0.95, "ACTIONS_PROCESSES": 1.1, "DOMAINS_CONTEXT": 1.05, "RELATIONS_STATES": 0.95},
    },
    {
        "id": "dual_phi",
        "label": "🦉 psc-dual-phi-imci-488thr (Dual-Phi 488 Thr • 32GB GDDR5)",
        "short": "🦉 Dual-Phi 488-Thr IMCI",
        "hardware": "2× Xeon Phi 7120P • 488 HW Thr • 512-bit IMCI",
        "description": "Wide 512-bit IMCI vector engine across twin Xeon Phis: emits full parallel modifier lanes and emphasizes relational/structural invariants.",
        "max_mods": 3,
        "max_subs": 2,
        "emphasis_cat": "RELATIONS_STATES",
        "temp": 0.11,
        "quant_bits": 0,
        "cat_bias": {"ENTITY_TYPE": 1.0, "ATTRIBUTES": 0.95, "ACTIONS_PROCESSES": 1.1, "DOMAINS_CONTEXT": 1.1, "RELATIONS_STATES": 1.25},
    },
    {
        "id": "deepseek236",
        "label": "🚀 psc-deepseek-cardified-moe (Dual Tesla M40 • 24,576 Cards)",
        "short": "🚀 DeepSeek Cardified MoE",
        "hardware": "2× Tesla M40 48GB GDDR5 • 2-bit PTX GEMV",
        "description": "24,576 SwiGLU expert cards on Dual Tesla M40s: applies 2-bit weight quantization (0.5 step) across broad-domain MoE concepts.",
        "max_mods": 3,
        "max_subs": 2,
        "emphasis_cat": "DOMAINS_CONTEXT",
        "temp": 0.12,
        "quant_bits": 2,
        "cat_bias": {"ENTITY_TYPE": 1.05, "ATTRIBUTES": 1.0, "ACTIONS_PROCESSES": 1.05, "DOMAINS_CONTEXT": 1.15, "RELATIONS_STATES": 1.05},
    },
    {
        "id": "qwen_math",
        "label": "📐 psc-axiomatic-symbolic-math (Axiomatic Math Sieve • O(1))",
        "short": "📐 Axiomatic Math Sieve",
        "hardware": "Deterministic O(1) Symbolic Sieve • 256 Cards",
        "description": "Strict axiomatic math/code sieve: strips extra modifiers, boosts formal domain & relation tokens, and locks in guesses with ultra-sharp T=0.07.",
        "max_mods": 2,
        "max_subs": 2,
        "emphasis_cat": "DOMAINS_CONTEXT",
        "temp": 0.07,
        "quant_bits": 0,
        "cat_bias": {"ENTITY_TYPE": 0.9, "ATTRIBUTES": 0.8, "ACTIONS_PROCESSES": 1.15, "DOMAINS_CONTEXT": 1.3, "RELATIONS_STATES": 1.3},
    },
    {
        "id": "gemma4_synthesis",
        "label": "📄 psc-gemma4-cardified-synthesis (Gemma 4 Sliced SwiGLU • 256 Cards)",
        "short": "📄 Gemma 4 Synthesis",
        "hardware": "Gemma 4 E4B Sliced SwiGLU • 256 Tier-SSS Cards",
        "description": "Document & prose synthesis guild: emphasizes descriptive attributes and entity categories with a softer epistemic distribution (T=0.15).",
        "max_mods": 3,
        "max_subs": 2,
        "emphasis_cat": "ATTRIBUTES",
        "temp": 0.15,
        "quant_bits": 0,
        "cat_bias": {"ENTITY_TYPE": 1.2, "ATTRIBUTES": 1.25, "ACTIONS_PROCESSES": 0.95, "DOMAINS_CONTEXT": 1.0, "RELATIONS_STATES": 0.9},
    },
    {
        "id": "phi_single_local",
        "label": "💠 psc-phi-local-mmio-244thr (ROG Phi #1 Local MMIO • 244 Thr)",
        "short": "💠 ROG Phi #1 Local MMIO",
        "hardware": "Single Xeon Phi 7120P • BAR 0x7800000000 • 244 Thr",
        "description": "Single-coprocessor local MMIO path: tighter memory budget emits at most 1 sub-concept (!1) with 2 modifiers per slot.",
        "max_mods": 2,
        "max_subs": 1,
        "emphasis_cat": None,
        "temp": 0.14,
        "quant_bits": 0,
        "cat_bias": {"ENTITY_TYPE": 1.0, "ATTRIBUTES": 0.95, "ACTIONS_PROCESSES": 1.05, "DOMAINS_CONTEXT": 1.05, "RELATIONS_STATES": 1.0},
    },
    {
        "id": "kimi_linear",
        "label": "🌙 psc-kimi-k1.5-linear-moe (Moonshot Kimi Linear State • O(1) 64KB Cache)",
        "short": "🌙 Kimi k1.5 Linear State",
        "hardware": "O(1) 64KB Linear Recurrent State • Top-2 SwiGLU",
        "description": "Linear recurrent state mixer: emphasizes sequential/stateful relations and tracks progressive clue steps cleanly in constant cache.",
        "max_mods": 3,
        "max_subs": 2,
        "emphasis_cat": "RELATIONS_STATES",
        "temp": 0.11,
        "quant_bits": 0,
        "cat_bias": {"ENTITY_TYPE": 1.0, "ATTRIBUTES": 0.95, "ACTIONS_PROCESSES": 1.15, "DOMAINS_CONTEXT": 1.05, "RELATIONS_STATES": 1.2},
    },
    {
        "id": "ludic_solver",
        "label": "🎲 psc-ludic-solver (Ludological Problem-Solving Swarm • MDA & Building Blocks)",
        "short": "🎲 Ludic Solver Swarm",
        "hardware": "MDA + 150 Tabletop Mechanisms + Digital Ludeme AST",
        "description": "Game-theoretic ludological solver: plays compact high-leverage clues emphasizing actions/mechanics and relational constraints.",
        "max_mods": 2,
        "max_subs": 2,
        "emphasis_cat": "ACTIONS_PROCESSES",
        "temp": 0.13,
        "quant_bits": 0,
        "cat_bias": {"ENTITY_TYPE": 0.95, "ATTRIBUTES": 0.9, "ACTIONS_PROCESSES": 1.3, "DOMAINS_CONTEXT": 1.0, "RELATIONS_STATES": 1.25},
    },
    {
        "id": "polylithic_moe",
        "label": "🌐 psc-polylithic-moe-swarm (Dynamic MoE Swarm • K=16-128)",
        "short": "🌐 Polylithic Dynamic-K MoE",
        "hardware": "Adaptive K=16..128 Sparse MoE • 5 Buses",
        "description": "Entropy-adaptive Dynamic-K router spanning RTX, Dual-Phi, and M40 shards with balanced domain & action expert routing.",
        "max_mods": 3,
        "max_subs": 2,
        "emphasis_cat": "ACTIONS_PROCESSES",
        "temp": 0.12,
        "quant_bits": 0,
        "cat_bias": {"ENTITY_TYPE": 1.05, "ATTRIBUTES": 1.0, "ACTIONS_PROCESSES": 1.15, "DOMAINS_CONTEXT": 1.1, "RELATIONS_STATES": 1.05},
    },
]

POLYLITHIC_AI_BY_ID: Dict[str, Dict] = {ai["id"]: ai for ai in POLYLITHIC_AIS}


def encode_with_deck(entry: Dict, deck_id: str = "omniverse_fused",
                     concept_name: Optional[str] = None, use_learned: bool = False) -> Dict:
    """
    Agent A (Polylithic Encoder): constructs a Concept icon packet shaped by
    the selected Polylithic AI's modifier budget, sub-concept depth, and
    specialist category emphasis (plus learned icon solve-gain ranking when enabled).
    """
    prof = POLYLITHIC_AI_BY_ID.get(deck_id, POLYLITHIC_AI_BY_ID["omniverse_fused"])
    max_mods = prof["max_mods"]
    max_subs = prof["max_subs"]
    emph = prof["emphasis_cat"]
    gain_map: Dict[str, float] = {}
    if use_learned and concept_name:
        st = _get_learned_overlay()
        gain_map = st.get("icon_gain", {}).get(concept_name, {})

    def _shape_mods(mods: List[str]) -> List[str]:
        ordered = list(mods)
        if gain_map:
            ordered = [m for _, m in sorted(enumerate(ordered), key=lambda im: (-gain_map.get(im[1], 0.0), im[0]))]
        sliced = list(ordered[:max_mods])
        if emph:
            for m in sliced:
                if ICON_TO_CATEGORY.get(m) == emph:
                    sliced.append(m)  # Double-cube emphasis in Concept!
                    break
        return sliced

    main_head, main_mods = entry["main"]
    shaped_subs = []
    for sub_head, sub_mods in entry.get("subs", [])[:max_subs]:
        shaped_subs.append((sub_head, _shape_mods(sub_mods)))

    return {"main": (main_head, _shape_mods(main_mods)), "subs": shaped_subs}


# ==============================================================================
# 5. ENCODER / DECODER AGENTS & MECHANISTIC TRACE METRICS
# ==============================================================================
def inject_frontic_ambiguity(packet: Dict, ambiguity_rate: float, rng: random.Random,
                             corrupt_heads: bool = False) -> Dict:
    """
    Simulates Frontic L1/L2 learner ambiguity by randomly dropping or replacing
    a fraction of non-primary modifier icons with same-category sibling icons.
    With corrupt_heads=True the head icons (? main and each !k) can also be swapped
    for a same-category sibling (harsher channel; exposes the real breaking point).
    """
    if ambiguity_rate <= 0.0:
        return packet
    main_icon, main_mods = packet["main"]
    if corrupt_heads and rng.random() < ambiguity_rate:
        main_icon = rng.choice(ICON_BOARD.get(ICON_TO_CATEGORY.get(main_icon, "ENTITY_TYPE"), [main_icon]))
    new_main_mods = []
    for m in main_mods:
        if rng.random() < ambiguity_rate:
            siblings = ICON_BOARD.get(ICON_TO_CATEGORY.get(m, "ATTRIBUTES"), ["BIG"])
            new_main_mods.append(rng.choice(siblings))
        else:
            new_main_mods.append(m)

    new_subs = []
    for sub_icon, sub_mods in packet.get("subs", []):
        if corrupt_heads and rng.random() < ambiguity_rate:
            sub_icon = rng.choice(ICON_BOARD.get(ICON_TO_CATEGORY.get(sub_icon, "ENTITY_TYPE"), [sub_icon]))
        new_sub_mods = []
        for m in sub_mods:
            if rng.random() < ambiguity_rate:
                continue  # drop modifier (L1/L2 ellipsis ambiguity)
            new_sub_mods.append(m)
        new_subs.append((sub_icon, new_sub_mods))

    return {"main": (main_icon, new_main_mods), "subs": new_subs}


def _packet_icon_weights(packet: Dict) -> Dict[str, float]:
    """
    Diagnostic upper-bound grammar feature extractor (used ONLY when `oracle_reference=True`
    to verify lossless Frontic channel capacity). Live & default gameplay uses the blind
    asymmetric `_decoder_concept_weights` / `_decoder_query_weights` over `DECODER_KB`.
    """
    weights: Dict[str, float] = {}

    def _add(key: str, val: float) -> None:
        weights[key] = weights.get(key, 0.0) + val

    main_icon, main_mods = packet["main"]
    _add(main_icon, 2.0)
    _add("H0:" + main_icon, 2.4)
    for idx_m, m in enumerate(main_mods):
        _add(m, 1.0)
        _add("M0:" + m, 1.15)
        if idx_m == 0:
            _add("P0:" + m, 0.5)
    for idx_s, (sub_icon, sub_mods) in enumerate(packet.get("subs", []), start=1):
        _add(sub_icon, 1.0)
        _add(f"S{idx_s}:{sub_icon}", 1.35)
        for m in sub_mods:
            _add(m, 0.7)
            _add(f"MS{idx_s}:{m}", 0.85)
    return weights


def _decoder_concept_weights(name: str) -> Dict[str, float]:
    """
    Agent B's INDEPENDENT world-knowledge representation for `name`:
      - Reads ONLY `DECODER_KB[name]` (or `auto_decoder_kb_for_phrase(name)` for ad-hoc words).
      - NEVER accesses `CONCEPT_LEXICON[name]["main"]` or `["subs"]`.
      - Contains ZERO Encoder slot-position tags (`H0`, `M0`, `P0`, `S1`, `S2`, `MS1`, `MS2`).
    """
    pairs = DECODER_KB.get(name)
    if pairs is None:
        pairs = auto_decoder_kb_for_phrase(name)
        DECODER_KB[name] = pairs
    weights: Dict[str, float] = {}
    for ic, sal in pairs:
        f_sal = float(sal)
        weights[ic] = weights.get(ic, 0.0) + f_sal
        if f_sal >= 2.2:
            t_key = "TYPE:" + ic
            weights[t_key] = weights.get(t_key, 0.0) + round(f_sal * 0.9, 4)
    return weights


def _decoder_query_weights(packet: Dict) -> Dict[str, float]:
    """
    Maps an observed incoming Frontic wire packet (`?MAIN[...]` + `!k:SUB[...]`) into
    unscripted ontological type + flat trait weights so the Guesser AI reasons over
    the icons on the board without knowing Encoder's private `!1`/`!2` template order.
    """
    weights: Dict[str, float] = {}

    def _add(key: str, val: float) -> None:
        weights[key] = weights.get(key, 0.0) + val

    main_icon, main_mods = packet["main"]
    _add(main_icon, 2.5)
    _add("TYPE:" + main_icon, 2.2)
    for m in main_mods:
        _add(m, 1.35)
    for sub_icon, sub_mods in packet.get("subs", []):
        _add(sub_icon, 1.25)
        for m in sub_mods:
            _add(m, 0.90)
    return weights


def audit_information_barrier() -> Dict:
    """
    Verifies strict epistemic separation (anti-cheat barrier) between the Clue-Giver AI
    (`CONCEPT_LEXICON`) and the Guesser AI (`DECODER_KB`).
    """
    identical = 0
    jaccards: List[float] = []
    slot_tag_leaks = 0
    for name, ent in sorted(CONCEPT_LEXICON.items()):
        enc_set: Set[str] = {ent["main"][0]} | set(ent["main"][1])
        for sh, sm in ent.get("subs", []):
            enc_set.add(sh)
            enc_set.update(sm)
        cw = _decoder_concept_weights(name)
        for k in cw:
            if k.startswith(("H0:", "M0:", "P0:", "S1:", "S2:", "MS1:", "MS2:")):
                slot_tag_leaks += 1
        dec_set = {k for k in cw if ":" not in k}
        if dec_set == enc_set:
            identical += 1
        union_n = len(enc_set | dec_set) or 1
        jaccards.append(len(enc_set & dec_set) / float(union_n))
    dec_vars = decode_symbolic_distribution.__code__.co_varnames[:decode_symbolic_distribution.__code__.co_argcount]
    avg_jac = round(sum(jaccards) / float(len(jaccards) or 1), 4)
    return {
        "concepts_audited": len(CONCEPT_LEXICON),
        "identical_icon_sets": identical,
        "avg_jaccard_overlap": avg_jac,
        "min_jaccard_overlap": round(min(jaccards) if jaccards else 0.0, 4),
        "max_jaccard_overlap": round(max(jaccards) if jaccards else 0.0, 4),
        "slot_tag_leaks": slot_tag_leaks,
        "decoder_accepts_target_arg": ("target" in dec_vars or "secret" in dec_vars or "answer" in dec_vars),
        "blind_barrier_verified": (
            identical == 0
            and avg_jac < 0.65
            and slot_tag_leaks == 0
            and "target" not in dec_vars
        ),
    }


_LEX_INDEX_CACHE: Dict[Tuple[int, int, bool, bool], Tuple[List[str], Dict[str, List[Tuple[int, float]]]]] = {}
_LEARNED_OVERLAY_CACHE: Optional[Dict] = None


def invalidate_learned_cache() -> None:
    global _LEARNED_OVERLAY_CACHE
    _LEARNED_OVERLAY_CACHE = None
    _LEX_INDEX_CACHE.clear()


def _get_learned_overlay() -> Dict:
    global _LEARNED_OVERLAY_CACHE
    if _LEARNED_OVERLAY_CACHE is None:
        try:
            import psc_96_learner
            _LEARNED_OVERLAY_CACHE = psc_96_learner.load_learned_state()
        except Exception:
            _LEARNED_OVERLAY_CACHE = {}
    return _LEARNED_OVERLAY_CACHE


def _get_lexicon_index(
    lex: Dict[str, Dict],
    use_learned: bool = False,
    oracle_reference: bool = False,
) -> Tuple[List[str], Dict[str, List[Tuple[int, float]]]]:
    cache_key = (id(lex), len(lex), bool(use_learned), bool(oracle_reference))
    cached = _LEX_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    c_deltas = _get_learned_overlay().get("concept_deltas", {}) if use_learned else {}
    names = sorted(lex.keys())
    inv: Dict[str, List[Tuple[int, float]]] = {}
    for idx, name in enumerate(names):
        cw = _packet_icon_weights(lex[name]) if oracle_reference else _decoder_concept_weights(name)
        if use_learned and name in c_deltas:
            for dk, dv in c_deltas[name].items():
                cw[dk] = max(0.05, cw.get(dk, 0.0) + float(dv))
        cn = math.sqrt(sum(v * v for v in cw.values())) or 1.0
        inv_cn = 1.0 / cn
        for k, v in cw.items():
            inv.setdefault(k, []).append((idx, v * inv_cn))
    _LEX_INDEX_CACHE.clear()
    _LEX_INDEX_CACHE[cache_key] = (names, inv)
    return names, inv


def decode_symbolic_distribution(
    packet: Dict,
    lexicon: Dict[str, Dict] = None,
    deck_id: str = "omniverse_fused",
    use_learned: bool = False,
    oracle_reference: bool = False,
) -> Tuple[List[Tuple[str, float]], float]:
    """
    Agent B (Blind Symbolic Micro-Card Decoder):
    By default (`oracle_reference=False`), scores incoming Frontic wire clues strictly
    against `DECODER_KB` (an independent world-knowledge base with 0/990 identical icon
    sets and zero Encoder slot tags), never reading `CONCEPT_LEXICON` clue scripts or `target`.
    """
    lex = lexicon if lexicon is not None else CONCEPT_LEXICON
    prof = POLYLITHIC_AI_BY_ID.get(deck_id, POLYLITHIC_AI_BY_ID["omniverse_fused"])
    cat_bias = prof["cat_bias"]
    quant_bits = prof["quant_bits"]
    temp = prof["temp"]

    raw_q = _packet_icon_weights(packet) if oracle_reference else _decoder_query_weights(packet)
    q_weights: Dict[str, float] = {}
    for k, v in raw_q.items():
        base_icon = k.split(":", 1)[1] if ":" in k else k
        w = v * cat_bias.get(ICON_TO_CATEGORY.get(base_icon, "ENTITY_TYPE"), 1.0)
        if quant_bits == 2:
            w = math.floor(w * 2.0 + 0.5) / 2.0  # Cross-runtime IEEE-754 exact 2-bit step
        q_weights[k] = w

    q_norm = math.sqrt(sum(v * v for v in q_weights.values())) or 1.0
    inv_qn = 1.0 / q_norm

    names, inv = _get_lexicon_index(lex, use_learned=use_learned, oracle_reference=oracle_reference)
    n_len = len(names)
    scores = [0.0] * n_len
    for k, qw in q_weights.items():
        postings = inv.get(k)
        if postings:
            scaled = qw * inv_qn
            for idx, cn_v in postings:
                scores[idx] += scaled * cn_v

    max_s = max(scores) if scores else 0.0
    eff_temp = temp * math.sqrt(math.log(25.0) / math.log(max(25.0, float(n_len))))
    inv_temp = 1.0 / eff_temp
    _exp = math.exp
    exps = [_exp((s - max_s) * inv_temp) for s in scores]
    z = sum(exps) or 1.0
    inv_z = 1.0 / z
    probs = [(names[i], exps[i] * inv_z) for i in range(n_len)]
    probs.sort(key=lambda x: (-x[1], x[0]))

    _log2 = math.log
    entropy = -sum(p * _log2(p, 2) for _, p in probs if p > 1e-12)
    return probs, round(entropy, 4)


_DOMAIN_REANCHORS: Dict[str, List[str]] = {
    "tabletop_challenge": ["LANGUAGE", "IDEA"],
    "computer_science": ["CODE", "MATH"],
    "psc_hardware": ["HARDWARE", "CHIP"],
    "science": ["SCIENCE", "PHYSICS"],
    "nature_animals": ["BIOLOGY", "ANIMAL"],
    "classic_concept": ["MACHINE", "TOOL", "OBJECT"],
    "tabletop_easy": ["OBJECT", "PLACE", "TOOL"],
    "tabletop_hard": ["STORY", "PLACE", "PERSON"],
    "culture_history_space": ["STORY", "PLACE", "SPACE"],
}


def encoder_pivot_candidates(entry: Dict, packet: Dict) -> List[str]:
    """
    Strictly blind speaker-side `?`-category pivot candidates:
    Derived ONLY from the Clue-Giver's own `!1` sub-concept head, card domain,
    and main-slot entity modifiers — NEVER reading `DECODER_KB` or decoder probabilities.
    """
    orig_h, orig_m = packet["main"]
    cands: List[str] = []
    if packet.get("subs"):
        sh0 = packet["subs"][0][0]
        if sh0 != orig_h:
            cands.append(sh0)
    for dh in _DOMAIN_REANCHORS.get(entry.get("domain", ""), ["OBJECT", "IDEA"]):
        if dh != orig_h and dh not in cands:
            cands.append(dh)
    for m in orig_m:
        if ICON_TO_CATEGORY.get(m) == "ENTITY_TYPE" and m != orig_h and m not in cands:
            cands.append(m)
            break
    return cands[:3]


def run_ai_duel(
    target_concept: str,
    encoder_id: str = "omniverse_fused",
    decoder_id: str = "dual_phi",
    ambiguity: float = 0.0,
    seed: int = 42,
    corrupt_heads: bool = False,
    mode: str = "symbolic",
    use_learned: bool = False,
    allow_pivot: bool = True,
) -> Dict:
    """Runs an AI-vs-AI Concept duel between two selected Polylithic AIs (with blind ?-pivot repair)."""
    if target_concept not in CONCEPT_LEXICON:
        raise KeyError(f"Unknown concept {target_concept!r}")
    if encoder_id not in POLYLITHIC_AI_BY_ID:
        raise KeyError(f"Unknown encoder AI {encoder_id!r}")
    if decoder_id not in POLYLITHIC_AI_BY_ID:
        raise KeyError(f"Unknown decoder AI {decoder_id!r}")

    t0 = time.perf_counter()
    rng = random.Random(seed)
    base_entry = CONCEPT_LEXICON[target_concept]
    encoded_clean = encode_with_deck(base_entry, encoder_id, concept_name=target_concept, use_learned=use_learned)
    full_packet = inject_frontic_ambiguity(
        encoded_clean,
        ambiguity_rate=ambiguity,
        rng=rng,
        corrupt_heads=corrupt_heads,
    )

    sub_list = full_packet["subs"]
    stages = [{"main": full_packet["main"], "subs": []}]
    if len(sub_list) >= 1:
        stages.append({"main": full_packet["main"], "subs": sub_list[:1]})
    if len(sub_list) >= 2:
        stages.append({"main": full_packet["main"], "subs": sub_list})

    steps = []
    first_solved_step = None
    active_packet = full_packet
    pivoted_head: Optional[str] = None

    for step_idx, stage_pkt in enumerate(stages, start=1):
        wire = serialize_frontic_packet(stage_pkt)
        parsed = parse_frontic_packet(wire)
        dist, entropy = decode_symbolic_distribution(parsed, deck_id=decoder_id, use_learned=use_learned)
        top_guess, top_prob = dist[0]
        if top_guess == target_concept and first_solved_step is None:
            first_solved_step = step_idx
        target_prob = dict(dist).get(target_concept, 0.0)
        steps.append({
            "step": step_idx,
            "wire": wire,
            "top_guess": top_guess,
            "top_prob": round(top_prob, 4),
            "target_prob": round(target_prob, 4),
            "entropy_bits": entropy,
            "top3": [(k, round(p, 4)) for k, p in dist[:3]],
            "pivoted_from": None,
        })

    pre_pivot_step = steps[-1]
    # Pragmatic Blind ?-Category Pivot:
    # Hearing ONLY that Guesser's spoken top_guess != target_concept after the initial clues,
    # Clue-Giver re-anchors `?` using its own sub-head / domain category (keeping orig_h in mods).
    if allow_pivot and steps[-1]["top_guess"] != target_concept:
        orig_h, orig_m = full_packet["main"]
        for piv_h in encoder_pivot_candidates(base_entry, full_packet):
            piv_pkt = {"main": (piv_h, [orig_h] + list(orig_m)), "subs": sub_list}
            step_idx = len(steps) + 1
            wire = serialize_frontic_packet(piv_pkt)
            parsed = parse_frontic_packet(wire)
            dist, entropy = decode_symbolic_distribution(parsed, deck_id=decoder_id, use_learned=use_learned)
            top_guess, top_prob = dist[0]
            target_prob = dict(dist).get(target_concept, 0.0)
            active_packet = piv_pkt
            pivoted_head = piv_h
            steps.append({
                "step": step_idx,
                "wire": wire,
                "top_guess": top_guess,
                "top_prob": round(top_prob, 4),
                "target_prob": round(target_prob, 4),
                "entropy_bits": entropy,
                "top3": [(k, round(p, 4)) for k, p in dist[:3]],
                "pivoted_from": orig_h,
            })
            if top_guess == target_concept:
                if first_solved_step is None:
                    first_solved_step = step_idx
                break

    final_step = steps[-1]
    solved = (final_step["top_guess"] == target_concept)
    max_entropy = math.log(len(CONCEPT_LEXICON), 2)
    entropy_drop = max(0.0, max_entropy - final_step["entropy_bits"])
    info_gain_norm = min(1.0, entropy_drop / max_entropy) if max_entropy > 0 else 0.0
    frs = round(0.5 * info_gain_norm + 0.5 * final_step["target_prob"], 4)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    live_decoder_reply = None
    if mode == "live":
        live_prompt = (
            "Open-vocabulary zero-speech Concept decoding task (no candidate list provided). "
            f"Given ONLY this Frontic icon packet: {final_step['wire']} — infer the English "
            "word, phrase, or concept being signaled. Reply with ONLY the guessed concept name."
        )
        try:
            payload = json.dumps({
                "prompt": live_prompt,
                "deck": decoder_id,
                "engine": decoder_id,
                "max_tokens": 32,
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:9090/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                live_decoder_reply = (data.get("reply") or "").strip()
        except Exception as exc:
            live_decoder_reply = f"[live_endpoint_unavailable: {exc}]"

    return {
        "target": target_concept,
        "encoder": encoder_id,
        "decoder": decoder_id,
        "solved": solved,
        "first_solved_step": first_solved_step,
        "pivoted_head": pivoted_head,
        "pre_pivot_guess": pre_pivot_step["top_guess"],
        "pre_pivot_wire": pre_pivot_step["wire"],
        "final_guess": final_step["top_guess"],
        "final_prob": final_step["top_prob"],
        "frontic_resistance_score": frs,
        "wire_clean": serialize_frontic_packet(encoded_clean),
        "wire_final": final_step["wire"],
        "elapsed_ms": elapsed_ms,
        "steps": steps,
        "live_decoder_reply": live_decoder_reply,
    }


def run_mechanistic_trace(
    target_concept: str,
    ambiguity: float = 0.0,
    seed: int = 42,
    mode: str = "symbolic",
    corrupt_heads: bool = False,
    oracle_reference: bool = False,
    use_learned: bool = False,
) -> Dict:
    """
    Runs a multi-step Concept-Frontic signaling trace:
      Step 1: Main concept `?` only
      Step 2: Main `?` + `!1`
      Step 3: Full packet (`?` + all `!k`)
    Computes entropy reduction, token count, and Frontic Resistance Score (0.0–1.0).
    """
    if target_concept not in CONCEPT_LEXICON:
        raise KeyError(f"Unknown concept {target_concept!r}. Available: {sorted(CONCEPT_LEXICON.keys())}")

    t0 = time.perf_counter()
    rng = random.Random(seed)
    base_entry = CONCEPT_LEXICON[target_concept]
    full_packet = inject_frontic_ambiguity(
        {"main": base_entry["main"], "subs": base_entry["subs"]},
        ambiguity_rate=ambiguity,
        rng=rng,
        corrupt_heads=corrupt_heads,
    )

    steps = []
    # Progressive clue reveal: ? only -> ? + !1 -> full
    sub_list = full_packet["subs"]
    stages = [
        {"main": full_packet["main"], "subs": []},
        {"main": full_packet["main"], "subs": sub_list[:1]},
        {"main": full_packet["main"], "subs": sub_list},
    ]

    for step_idx, stage_pkt in enumerate(stages, start=1):
        wire = serialize_frontic_packet(stage_pkt)
        parsed = parse_frontic_packet(wire)  # proves round-trip channel fidelity
        dist, entropy = decode_symbolic_distribution(
            parsed, use_learned=use_learned, oracle_reference=oracle_reference
        )
        top_guess, top_prob = dist[0]
        target_prob = dict(dist).get(target_concept, 0.0)
        steps.append({
            "step": step_idx,
            "wire": wire,
            "top_guess": top_guess,
            "top_prob": round(top_prob, 4),
            "target_prob": round(target_prob, 4),
            "entropy_bits": entropy,
            "top3": [(k, round(p, 4)) for k, p in dist[:3]],
        })

    final_step = steps[-1]
    solved = (final_step["top_guess"] == target_concept)
    max_entropy = math.log(len(CONCEPT_LEXICON), 2)
    entropy_drop = max(0.0, max_entropy - final_step["entropy_bits"])
    # Frontic Resistance Score: how cleanly the constrained symbolic grammar resists
    # ambiguity/collapse (combines normalized information gain + target confidence)
    info_gain_norm = min(1.0, entropy_drop / max_entropy) if max_entropy > 0 else 0.0
    frontic_resistance_score = round(0.5 * info_gain_norm + 0.5 * final_step["target_prob"], 4)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    live_decoder_reply = None
    if mode == "live":
        live_prompt = (
            "Open-vocabulary zero-speech Concept decoding task (no candidate list provided). "
            f"Given ONLY this Frontic icon packet: {final_step['wire']} — infer the English "
            "word, phrase, or concept being signaled. Reply with ONLY the guessed concept name."
        )
        try:
            payload = json.dumps({"prompt": live_prompt, "max_tokens": 32}).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:9090/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                live_decoder_reply = (data.get("reply") or "").strip()
        except Exception as exc:
            live_decoder_reply = f"[live_endpoint_unavailable: {exc}]"

    return {
        "target": target_concept,
        "domain": base_entry["domain"],
        "ambiguity": ambiguity,
        "solved": solved,
        "final_guess": final_step["top_guess"],
        "final_prob": final_step["top_prob"],
        "frontic_resistance_score": frontic_resistance_score,
        "wire_final": final_step["wire"],
        "elapsed_ms": elapsed_ms,
        "steps": steps,
        "live_decoder_reply": live_decoder_reply,
    }


def run_benchmark(ambiguity: float = 0.0, mode: str = "symbolic", corrupt_heads: bool = False,
                  seed: int = 42, oracle_reference: bool = False) -> Dict:
    results = []
    for name in sorted(CONCEPT_LEXICON.keys()):
        results.append(run_mechanistic_trace(name, ambiguity=ambiguity, mode=mode,
                                             corrupt_heads=corrupt_heads, seed=seed,
                                             oracle_reference=oracle_reference))
    solved_count = sum(1 for r in results if r["solved"])
    avg_frs = round(sum(r["frontic_resistance_score"] for r in results) / len(results), 4)
    avg_ms = round(sum(r["elapsed_ms"] for r in results) / len(results), 3)
    return {
        "icon_board_size": len(ALL_ICONS),
        "concepts_tested": len(results),
        "solved": solved_count,
        "accuracy": round(solved_count / len(results), 4),
        "avg_frontic_resistance_score": avg_frs,
        "avg_latency_ms": avg_ms,
        "ambiguity": ambiguity,
        "corrupt_heads": corrupt_heads,
        "oracle_reference": oracle_reference,
        "mode": mode,
        "results": results,
    }


# ==============================================================================
# 5. WEB PAYLOAD EXPORT (single source of truth for web/psc_96_concept_frontic.html)
# ==============================================================================
WEB_PAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
                        "web", "psc_96_concept_frontic.html")
WEB_DATA_BEGIN = "/*PSC96_DATA_BEGIN*/"
WEB_DATA_END = "/*PSC96_DATA_END*/"


def export_web_payload() -> Dict:
    """JSON-safe snapshot of the icon board + Encoder lexicon + independent Decoder KB + 110 unthemed cards."""
    lexicon = {}
    decoder_kb = {}
    for name in sorted(CONCEPT_LEXICON.keys()):
        entry = CONCEPT_LEXICON[name]
        item = {
            "domain": entry["domain"],
            "tier": get_concept_tier(name, entry),
            "main": [entry["main"][0], list(entry["main"][1])],
            "subs": [[i, list(m)] for i, m in entry["subs"]],
        }
        if entry.get("card") is not None:
            item["card"] = entry["card"]
        lexicon[name] = item
        kb_pairs = DECODER_KB.get(name) or auto_decoder_kb_for_phrase(name, item["tier"])
        decoder_kb[name] = [[ic, round(float(w), 2)] for ic, w in kb_pairs]
    default_tournament = None
    tourn_path = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "data", "psc_96_tournament_report.json")
    if os.path.exists(tourn_path):
        try:
            with open(tourn_path, encoding="utf-8") as tf:
                tr = json.load(tf)
            default_tournament = {
                "rounds_trained": tr.get("rounds_trained", 2000),
                "ai_ids": tr.get("ai_ids", []),
                "ablation": tr.get("ablation", {}),
                "encoder_avg_after": tr.get("encoder_avg_after", {}),
                "decoder_avg_after": tr.get("decoder_avg_after", {}),
                "matrix_before": tr.get("matrix_before", {}),
                "matrix_after": tr.get("matrix_after", {}),
            }
        except Exception:
            default_tournament = None
    return {
        "icon_board": {cat: list(icons) for cat, icons in ICON_BOARD.items()},
        "cards": CONCEPT_CARDS,
        "lexicon": lexicon,
        "decoder_kb": decoder_kb,
        "polylithic_ais": POLYLITHIC_AIS,
        "default_tournament": default_tournament,
    }


def render_web_data_block() -> str:
    payload = export_web_payload()
    board_js = json.dumps(payload["icon_board"], separators=(",", ":"), ensure_ascii=True)
    cards_lines = [json.dumps(c, separators=(",", ":"), ensure_ascii=True) for c in payload["cards"]]
    lex_lines = [
        "%s:%s" % (json.dumps(k, ensure_ascii=True), json.dumps(v, separators=(",", ":"), ensure_ascii=True))
        for k, v in payload["lexicon"].items()
    ]
    kb_lines = [
        "%s:%s" % (json.dumps(k, ensure_ascii=True), json.dumps(v, separators=(",", ":"), ensure_ascii=True))
        for k, v in payload["decoder_kb"].items()
    ]
    ais_lines = [json.dumps(a, separators=(",", ":"), ensure_ascii=True) for a in payload["polylithic_ais"]]
    tourn_js = json.dumps(payload.get("default_tournament"), separators=(",", ":"), ensure_ascii=True)
    body = (
        "{\n"
        ' "icon_board": ' + board_js + ",\n"
        ' "cards": [\n  ' + ",\n  ".join(cards_lines) + "\n ],\n"
        ' "lexicon": {\n  ' + ",\n  ".join(lex_lines) + "\n },\n"
        ' "decoder_kb": {\n  ' + ",\n  ".join(kb_lines) + "\n },\n"
        ' "polylithic_ais": [\n  ' + ",\n  ".join(ais_lines) + "\n ],\n"
        ' "default_tournament": ' + tourn_js + "\n"
        "}"
    )
    return "%s\nconst PSC96_DATA = %s;\n%s" % (WEB_DATA_BEGIN, body, WEB_DATA_END)


def sync_web_page(path: str = WEB_PAGE) -> bool:
    """Rewrites the embedded data block inside the web page. Returns True if changed."""
    with open(path, encoding="utf-8") as f:
        html = f.read()
    start = html.index(WEB_DATA_BEGIN)
    end = html.index(WEB_DATA_END) + len(WEB_DATA_END)
    new_html = html[:start] + render_web_data_block() + html[end:]
    if new_html == html:
        return False
    with open(path, "w", encoding="utf-8") as f:
        f.write(new_html)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="PSC-96: Concept-Style Dual-AI Icon Protocol & Frontic Mechanistic Tracing Harness"
    )
    parser.add_argument("--benchmark", action="store_true", help="Run full multi-domain Concept-Frontic benchmark")
    parser.add_argument("--trace", metavar="CONCEPT", help="Trace a single concept from the lexicon")
    parser.add_argument("--list-concepts", action="store_true", help="List available concepts in the lexicon")
    parser.add_argument("--draw-card", action="store_true", help="Draw one of the 110 unthemed 9-choice Concept cards")
    parser.add_argument("--card", type=int, metavar="NUM", help="Select specific unthemed card #1..110 (with --draw-card)")
    parser.add_argument("--import-words", metavar="FILE", help="Import custom newline-separated words/phrases into runtime lexicon")
    parser.add_argument("--list-ais", action="store_true", help="List all 10 selectable Polylithic AIs")
    parser.add_argument("--duel", nargs=2, metavar=("ENCODER_AI", "DECODER_AI"),
                        help=f"Pit two Polylithic AIs against each other (across --trace or all {len(CONCEPT_LEXICON)} concepts)")
    parser.add_argument("--ambiguity", type=float, default=0.0, help="Frontic L1/L2 ambiguity injection rate (0.0-0.5)")
    parser.add_argument("--mode", choices=["symbolic", "live"], default="symbolic", help="Decoder mode")
    parser.add_argument("--corrupt-heads", action="store_true",
                        help="Also corrupt head icons (harsher channel noise)")
    parser.add_argument("--sweep", action="store_true",
                        help="Accuracy / FRS curve for ambiguity 0%%..50%% (use with --corrupt-heads)")
    parser.add_argument("--use-learned", action="store_true",
                        help="Apply learned LVQ prototype deltas and modifier rankings during duels/traces")
    parser.add_argument("--self-play", type=int, metavar="ROUNDS",
                        help="Run N noisy self-play rounds to refine the model via LVQ + clue ranking")
    parser.add_argument("--tournament", type=int, metavar="ROUNDS",
                        help="Run N-game 10x10 Polylithic AI round-robin blind tournament (e.g. 2000)")
    parser.add_argument("--no-pivot", action="store_true",
                        help="Disable pragmatic ?-category pivot during --duel")
    parser.add_argument("--learned-status", action="store_true",
                        help="Print summary of learned game deltas and repaired confusions")
    parser.add_argument("--reset-learned", action="store_true",
                        help="Reset learned LVQ deltas back to zero")
    parser.add_argument("--audit-barrier", action="store_true",
                        help="Verify anti-cheat epistemic separation between Encoder lexicon and Decoder KB")
    parser.add_argument("--export-json", action="store_true", help="Print web payload (icon board + lexicon)")
    parser.add_argument("--sync-web", action="store_true", help="Embed payload into web/psc_96_concept_frontic.html")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    if args.import_words:
        with open(args.import_words, encoding="utf-8") as wf:
            for raw_line in wf:
                phrase = raw_line.strip()
                if phrase and not phrase.startswith("#") and phrase not in CONCEPT_LEXICON:
                    CONCEPT_LEXICON[phrase] = auto_encode_custom_phrase(phrase)
                    DECODER_KB[phrase] = auto_decoder_kb_for_phrase(phrase)
        _LEX_INDEX_CACHE.clear()

    if args.audit_barrier:
        rep = audit_information_barrier()
        print(json.dumps(rep, indent=2))
        return 0 if rep["blind_barrier_verified"] else 1

    if args.reset_learned:
        import psc_96_learner
        st = psc_96_learner.reset_learned_state()
        invalidate_learned_cache()
        print(json.dumps(st, indent=2))
        return 0

    if args.learned_status:
        import psc_96_learner
        print(json.dumps(psc_96_learner.summarize_learned_for_api(), indent=2))
        return 0

    if args.tournament:
        import psc_96_learner
        rep = psc_96_learner.run_round_robin_tournament(
            rounds=args.tournament, ambiguity=args.ambiguity,
            corrupt_heads=bool(args.corrupt_heads or args.ambiguity > 0),
            cft_module=sys.modules[__name__],
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.self_play:
        import psc_96_learner
        rep = psc_96_learner.run_self_play_training(
            rounds=args.self_play, ambiguity=args.ambiguity,
            corrupt_heads=bool(args.corrupt_heads or args.ambiguity > 0),
            cft_module=sys.modules[__name__],
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.export_json:
        print(json.dumps(export_web_payload(), indent=1))
        return 0

    if args.sync_web:
        changed = sync_web_page()
        print("web page %s: %s" % ("updated" if changed else "already in sync", WEB_PAGE))
        return 0

    if args.sweep:
        print("ambiguity | accuracy (%d concepts x 20 seeds) | avg FRS   [corrupt_heads=%s]" % (len(CONCEPT_LEXICON), args.corrupt_heads))
        for step in range(0, 11):
            amb = step / 20.0
            ok = tot = 0
            frs = 0.0
            for seed in range(20):
                for name in sorted(CONCEPT_LEXICON.keys()):
                    r = run_mechanistic_trace(name, ambiguity=amb, seed=seed, corrupt_heads=args.corrupt_heads)
                    ok += 1 if r["solved"] else 0
                    tot += 1
                    frs += r["frontic_resistance_score"]
            print("  %4.0f%%   |   %6.1f%%                          | %.4f" % (amb * 100, 100.0 * ok / tot, frs / tot))
        return 0

    if args.list_ais:
        for ai in POLYLITHIC_AIS:
            print(f"  - {ai['id']:18s} | {ai['label']}")
        return 0

    if args.duel:
        enc_id, dec_id = args.duel
        targets = [args.trace] if args.trace else sorted(CONCEPT_LEXICON.keys())
        rows = [
            run_ai_duel(t, enc_id, dec_id, ambiguity=args.ambiguity,
                        corrupt_heads=args.corrupt_heads, mode=args.mode,
                        use_learned=args.use_learned, allow_pivot=not args.no_pivot)
            for t in targets
        ]
        if args.json:
            print(json.dumps(rows if len(rows) > 1 else rows[0], indent=2))
            return 0
        solved = sum(1 for r in rows if r["solved"])
        avg_frs = sum(r["frontic_resistance_score"] for r in rows) / len(rows)
        print(f"=== AI vs AI DUEL: {enc_id} (Encoder) -> {dec_id} (Decoder) | noise={args.ambiguity} ===")
        for r in rows:
            tag = f"PASS@step{r['first_solved_step']}" if r["solved"] else "FAIL"
            print(f"  [{tag:10s}] {r['target']:26s} -> {r['final_guess']:24s} FRS={r['frontic_resistance_score']:.4f}")
        print(f"Score: {solved}/{len(rows)} ({100.0*solved/len(rows):.1f}%) | Avg FRS={avg_frs:.4f}")
        return 0 if solved == len(rows) else 1

    if args.draw_card or args.card is not None:
        card = draw_tabletop_card(card_id=args.card)
        if args.json:
            print(json.dumps(card, indent=2))
        else:
            cid = card.get("id") or "RANDOM"
            print(f"=== CONCEPT UNTHEMED CARD #{cid} (3 Easy · 3 Hard · 3 Challenge) ===")
            for tier_key, label in [("easy", "EASY"), ("hard", "HARD"), ("challenge", "CHALLENGE")]:
                print(f"  [{label:9s}]  " + "  |  ".join(card[tier_key]))
        return 0

    if args.list_concepts:
        for name in sorted(CONCEPT_LEXICON.keys()):
            ent = CONCEPT_LEXICON[name]
            print(f"  - {name:32s} [{ent['domain']} | {get_concept_tier(name, ent)}]")
        return 0

    if args.trace:
        res = run_mechanistic_trace(args.trace, ambiguity=args.ambiguity, mode=args.mode,
                                    corrupt_heads=args.corrupt_heads)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"=== PSC-96 MECHANISTIC TRACE: {res['target']} (ambiguity={res['ambiguity']}) ===")
            for st in res["steps"]:
                print(
                    f"  Step {st['step']}: H={st['entropy_bits']:.3f}b | "
                    f"Top='{st['top_guess']}' ({st['top_prob']*100:.1f}%) | Wire: {st['wire']}"
                )
            print(
                f"Result: {'PASS' if res['solved'] else 'FAIL'} | "
                f"Frontic Resistance Score={res['frontic_resistance_score']} | {res['elapsed_ms']}ms"
            )
        return 0 if res["solved"] else 1

    # Default: run benchmark
    summary = run_benchmark(ambiguity=args.ambiguity, mode=args.mode, corrupt_heads=args.corrupt_heads)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("=" * 78)
        print(
            f"PSC-96 CONCEPT-FRONTIC BENCHMARK ({summary['icon_board_size']} Icons | "
            f"Mode={summary['mode']} | Ambiguity={summary['ambiguity']})"
        )
        print("=" * 78)
        for r in summary["results"]:
            tag = "PASS" if r["solved"] else "FAIL"
            print(
                f"  [{tag}] {r['target']:26s} -> {r['final_guess']:26s} "
                f"FRS={r['frontic_resistance_score']:.4f} ({r['elapsed_ms']:.2f}ms)"
            )
            print(f"         Wire: {r['wire_final']}")
        print("-" * 78)
        print(
            f"Summary: {summary['solved']}/{summary['concepts_tested']} solved "
            f"({summary['accuracy']*100:.1f}%) | Avg Frontic Resistance Score: "
            f"{summary['avg_frontic_resistance_score']} | Avg Latency: {summary['avg_latency_ms']}ms"
        )
    return 0 if summary["solved"] == summary["concepts_tested"] else 1


if __name__ == "__main__":
    sys.exit(main())

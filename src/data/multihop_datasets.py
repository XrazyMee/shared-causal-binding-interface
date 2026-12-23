from __future__ import annotations

import ast
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from tqdm import tqdm

from src.data.binding_datasets import (
    EVAL_CITIES,
    EVAL_CONTAINERS,
    EVAL_COUNTRIES,
    EVAL_ITEMS,
    EVAL_NAMES,
    _append_span,
)
from src.data.vocab_filter import filter_shared_single_token_words
from src.eval.metrics import match_generated_answer
from src.utils.io import load_jsonl

# ==============================================================================
# Curated Disjoint Knowledge Tables for D5-Fact2Hop (Zero overlap with Anchors)
# ==============================================================================
COUNTRY_FACTS: list[dict[str, Any]] = [
    {"country": "France", "e1s": ["the Eiffel Tower", "the Louvre", "Sorbonne University", "Notre-Dame Cathedral", "the Palace of Versailles", "the city of Marseille", "the city of Lyon", "the Loire Valley", "the French Riviera", "Mont Saint-Michel"], "capital": "Paris", "continent": "Europe", "currency": "Euro", "language": "French"},
    {"country": "Germany", "e1s": ["the Brandenburg Gate", "Neuschwanstein Castle", "Cologne Cathedral", "the Black Forest", "Heidelberg University", "the city of Munich", "the city of Hamburg", "the city of Frankfurt", "the Autobahn network", "the Reichstag building"], "capital": "Berlin", "continent": "Europe", "currency": "Euro", "language": "German"},
    {"country": "Italy", "e1s": ["the Colosseum", "the Leaning Tower of Pisa", "the Sistine Chapel", "Pompeii", "the Uffizi Gallery", "the city of Venice", "the city of Milan", "the city of Florence", "the Amalfi Coast", "Mount Vesuvius"], "capital": "Rome", "continent": "Europe", "currency": "Euro", "language": "Italian"},
    {"country": "Spain", "e1s": ["the Alhambra", "Sagrada Familia", "the Prado Museum", "Park Guell", "the city of Barcelona", "the city of Seville", "the city of Valencia", "the Canary Islands", "the Costa del Sol", "the Guggenheim Bilbao"], "capital": "Madrid", "continent": "Europe", "currency": "Euro", "language": "Spanish"},
    {"country": "Japan", "e1s": ["Mount Fuji", "Kinkaku-ji Temple", "the Shinkansen bullet train", "Fushimi Inari Shrine", "the city of Kyoto", "the city of Osaka", "the city of Yokohama", "Himeji Castle", "the island of Hokkaido", "Tokyo Tower"], "capital": "Tokyo", "continent": "Asia", "currency": "Yen", "language": "Japanese"},
    {"country": "China", "e1s": ["the Great Wall", "the Forbidden City", "the Terracotta Army", "the Yangtze River", "the city of Shanghai", "the city of Guangzhou", "the city of Chengdu", "Peking University", "West Lake", "the Summer Palace"], "capital": "Beijing", "continent": "Asia", "currency": "Yuan", "language": "Mandarin"},
    {"country": "Brazil", "e1s": ["Christ the Redeemer", "Copacabana Beach", "Iguazu Falls", "the city of Rio de Janeiro", "the city of Sao Paulo", "the Pantanal wetlands", "Sugarloaf Mountain", "the Amazon Theatre", "the city of Salvador"], "capital": "Brasilia", "continent": "South America", "currency": "Real", "language": "Portuguese"},
    {"country": "Canada", "e1s": ["the CN Tower", "Banff National Park", "the city of Toronto", "the city of Vancouver", "the city of Montreal", "McGill University", "Stanley Park", "Parliament Hill", "Lake Louise"], "capital": "Ottawa", "continent": "North America", "currency": "Canadian Dollar", "language": "English"},
    {"country": "Egypt", "e1s": ["the Great Pyramid of Giza", "the Great Sphinx", "the Nile Delta", "the Valley of the Kings", "Karnak Temple", "the city of Alexandria", "the Suez Canal", "Abu Simbel", "the Library of Alexandria"], "capital": "Cairo", "continent": "Africa", "currency": "Egyptian Pound", "language": "Arabic"},
    {"country": "Greece", "e1s": ["the Parthenon", "the Acropolis", "Mount Olympus", "the island of Santorini", "the Oracle of Delphi", "the city of Thessaloniki", "the island of Crete", "the Palace of Knossos"], "capital": "Athens", "continent": "Europe", "currency": "Euro", "language": "Greek"},
    {"country": "India", "e1s": ["the Taj Mahal", "the Ganges River", "the city of Mumbai", "the city of Bengaluru", "the Red Fort", "the Golden Temple", "the Jaipur Palace", "IIT Bombay"], "capital": "New Delhi", "continent": "Asia", "currency": "Rupee", "language": "Hindi"},
    {"country": "Norway", "e1s": ["Geirangerfjord", "the city of Bergen", "the city of Tromso", "the Lofoten Islands", "Vigeland Park", "the Viking Ship Museum", "North Cape"], "capital": "Oslo", "continent": "Europe", "currency": "Krone", "language": "Norwegian"},
    {"country": "Sweden", "e1s": ["the Vasa Museum", "the city of Gothenburg", "the city of Malmo", "Uppsala University", "the Icehotel in Jukkasjarvi", "Gamla Stan", "Skansen"], "capital": "Stockholm", "continent": "Europe", "currency": "Krona", "language": "Swedish"},
    {"country": "Poland", "e1s": ["Wawel Castle", "the city of Krakow", "the city of Gdansk", "the Wieliczka Salt Mine", "the Tatra Mountains", "Jagiellonian University"], "capital": "Warsaw", "continent": "Europe", "currency": "Zloty", "language": "Polish"},
    {"country": "Turkey", "e1s": ["Hagia Sophia", "the Blue Mosque", "Cappadocia", "the city of Istanbul", "the ancient ruins of Ephesus", "Pamukkale", "Topkapi Palace"], "capital": "Ankara", "continent": "Asia", "currency": "Lira", "language": "Turkish"},
    {"country": "Peru", "e1s": ["Machu Picchu", "the city of Cusco", "the Nazca Lines", "Lake Titicaca", "the Sacred Valley", "the Inca Trail"], "capital": "Lima", "continent": "South America", "currency": "Sol", "language": "Spanish"},
    {"country": "Mexico", "e1s": ["Chichen Itza", "Teotihuacan", "the city of Guadalajara", "the city of Cancun", "Frida Kahlo Museum", "the Yucatan Peninsula"], "capital": "Mexico City", "continent": "North America", "currency": "Peso", "language": "Spanish"},
    {"country": "Australia", "e1s": ["the Sydney Opera House", "the Great Barrier Reef", "Uluru", "the city of Melbourne", "the city of Brisbane", "Bondi Beach"], "capital": "Canberra", "continent": "Oceania", "currency": "Australian Dollar", "language": "English"},
]

PERSON_FACTS: list[dict[str, Any]] = [
    {"person": "Albert Einstein", "e1s": ["the theory of general relativity", "the photoelectric effect paper", "the mass-energy equivalence formula E=mc^2", "special relativity"], "nationality": "Germany", "birth_city": "Ulm", "field": "physics", "century": "20th"},
    {"person": "William Shakespeare", "e1s": ["the play Hamlet", "the play Macbeth", "the play Othello", "the play Romeo and Juliet", "the play King Lear"], "nationality": "England", "birth_city": "Stratford-upon-Avon", "field": "literature", "century": "16th"},
    {"person": "Wolfgang Amadeus Mozart", "e1s": ["the opera The Magic Flute", "the opera Don Giovanni", "the opera The Marriage of Figaro", "Eine kleine Nachtmusik"], "nationality": "Austria", "birth_city": "Salzburg", "field": "music", "century": "18th"},
    {"person": "Ludwig van Beethoven", "e1s": ["the Ninth Symphony", "the Moonlight Sonata", "Fur Elise", "the Fifth Symphony"], "nationality": "Germany", "birth_city": "Bonn", "field": "music", "century": "18th"},
    {"person": "Leonardo da Vinci", "e1s": ["the Mona Lisa", "The Last Supper", "the Vitruvian Man drawing"], "nationality": "Italy", "birth_city": "Vinci", "field": "painting", "century": "15th"},
    {"person": "Pablo Picasso", "e1s": ["the painting Guernica", "Les Demoiselles d'Avignon", "The Old Guitarist"], "nationality": "Spain", "birth_city": "Malaga", "field": "painting", "century": "19th"},
    {"person": "Vincent van Gogh", "e1s": ["The Starry Night", "the Sunflowers painting series", "Cafe Terrace at Night"], "nationality": "Netherlands", "birth_city": "Zundert", "field": "painting", "century": "19th"},
    {"person": "Leo Tolstoy", "e1s": ["the novel War and Peace", "the novel Anna Karenina", "The Death of Ivan Ilyich"], "nationality": "Russia", "birth_city": "Yasnaya Polyana", "field": "literature", "century": "19th"},
    {"person": "Charles Dickens", "e1s": ["the novel Oliver Twist", "the novel Great Expectations", "A Tale of Two Cities", "A Christmas Carol"], "nationality": "England", "birth_city": "Portsmouth", "field": "literature", "century": "19th"},
    {"person": "Jane Austen", "e1s": ["the novel Pride and Prejudice", "the novel Sense and Sensibility", "the novel Emma"], "nationality": "England", "birth_city": "Steventon", "field": "literature", "century": "18th"},
    {"person": "George Orwell", "e1s": ["the novel 1984", "the novella Animal Farm", "Homage to Catalonia"], "nationality": "England", "birth_city": "Motihari", "field": "literature", "century": "20th"},
    {"person": "Ernest Hemingway", "e1s": ["The Old Man and the Sea", "A Farewell to Arms", "For Whom the Bell Tolls"], "nationality": "United States", "birth_city": "Oak Park", "field": "literature", "century": "19th"},
    {"person": "Mark Twain", "e1s": ["Adventures of Huckleberry Finn", "The Adventures of Tom Sawyer"], "nationality": "United States", "birth_city": "Florida", "field": "literature", "century": "19th"},
    {"person": "Miguel de Cervantes", "e1s": ["the novel Don Quixote", "Novelas ejemplares"], "nationality": "Spain", "birth_city": "Alcala de Henares", "field": "literature", "century": "16th"},
    {"person": "Dante Alighieri", "e1s": ["the Divine Comedy", "Inferno", "La Vita Nuova"], "nationality": "Italy", "birth_city": "Florence", "field": "literature", "century": "13th"},
    {"person": "Johann Sebastian Bach", "e1s": ["the Brandenburg Concertos", "the Goldberg Variations", "the Well-Tempered Clavier"], "nationality": "Germany", "birth_city": "Eisenach", "field": "music", "century": "17th"},
    {"person": "Antonio Vivaldi", "e1s": ["The Four Seasons", "the Gloria in D major"], "nationality": "Italy", "birth_city": "Venice", "field": "music", "century": "17th"},
    {"person": "Claude Monet", "e1s": ["the Water Lilies series", "Impression, Sunrise"], "nationality": "France", "birth_city": "Paris", "field": "painting", "century": "19th"},
    {"person": "Thomas Edison", "e1s": ["the practical incandescent light bulb", "the phonograph"], "nationality": "United States", "birth_city": "Milan", "field": "invention", "century": "19th"},
    {"person": "Alexander Fleming", "e1s": ["the discovery of penicillin", "the discovery of lysozyme"], "nationality": "Scotland", "birth_city": "Darvel", "field": "medicine", "century": "19th"},
    {"person": "Steve Jobs", "e1s": ["the co-founding of Apple", "the introduction of the iPhone"], "nationality": "United States", "birth_city": "San Francisco", "field": "technology", "century": "20th"},
    {"person": "Henry Ford", "e1s": ["the Ford Model T", "the Ford Motor Company"], "nationality": "United States", "birth_city": "Greenfield Township", "field": "engineering", "century": "19th"},
    {"person": "Fyodor Dostoevsky", "e1s": ["the novel Crime and Punishment", "the novel The Brothers Karamazov"], "nationality": "Russia", "birth_city": "Moscow", "field": "literature", "century": "19th"},
]

WORK_FACTS: list[dict[str, Any]] = [
    {"work": "Hamlet", "e1s": ["the character Prince Hamlet", "the character Ophelia", "the phrase 'To be, or not to be'", "the castle Elsinore in drama"], "creator": "William Shakespeare", "language": "English", "country": "England", "genre": "tragedy"},
    {"work": "Macbeth", "e1s": ["the character Lady Macbeth", "the character Banquo", "the three witches prophecy"], "creator": "William Shakespeare", "language": "English", "country": "England", "genre": "tragedy"},
    {"work": "Don Quixote", "e1s": ["the character Sancho Panza", "the scene of tilting at windmills", "the character Dulcinea"], "creator": "Miguel de Cervantes", "language": "Spanish", "country": "Spain", "genre": "novel"},
    {"work": "The Odyssey", "e1s": ["the character Odysseus", "the character Penelope", "the Cyclops Polyphemus episode", "the Siren song episode"], "creator": "Homer", "language": "Greek", "country": "Greece", "genre": "epic"},
    {"work": "Pride and Prejudice", "e1s": ["the character Elizabeth Bennet", "the character Mr. Darcy", "the estate Pemberley"], "creator": "Jane Austen", "language": "English", "country": "England", "genre": "novel"},
    {"work": "1984", "e1s": ["the character Winston Smith", "the slogan Big Brother is watching", "the concept of Newspeak"], "creator": "George Orwell", "language": "English", "country": "England", "genre": "dystopian"},
    {"work": "The Great Gatsby", "e1s": ["the character Jay Gatsby", "the character Daisy Buchanan", "the setting West Egg"], "creator": "F. Scott Fitzgerald", "language": "English", "country": "United States", "genre": "novel"},
    {"work": "Moby-Dick", "e1s": ["the character Captain Ahab", "the narrator Ishmael", "the ship Pequod"], "creator": "Herman Melville", "language": "English", "country": "United States", "genre": "novel"},
    {"work": "War and Peace", "e1s": ["the character Pierre Bezukhov", "the character Natasha Rostova", "the character Prince Andrei Bolkonsky"], "creator": "Leo Tolstoy", "language": "Russian", "country": "Russia", "genre": "novel"},
    {"work": "Crime and Punishment", "e1s": ["the character Rodion Raskolnikov", "the character Sonya Marmeladova"], "creator": "Fyodor Dostoevsky", "language": "Russian", "country": "Russia", "genre": "novel"},
    {"work": "The Divine Comedy", "e1s": ["the canticle Inferno", "the canticle Paradiso", "the guide Virgil in Christian epic"], "creator": "Dante Alighieri", "language": "Italian", "country": "Italy", "genre": "epic"},
    {"work": "Faust", "e1s": ["the character Mephistopheles", "the character Gretchen"], "creator": "Johann Wolfgang von Goethe", "language": "German", "country": "Germany", "genre": "play"},
    {"work": "Oliver Twist", "e1s": ["the character Fagin", "the character Artful Dodger"], "creator": "Charles Dickens", "language": "English", "country": "England", "genre": "novel"},
    {"work": "The Godfather", "e1s": ["the character Vito Corleone", "the character Michael Corleone"], "creator": "Francis Ford Coppola", "language": "English", "country": "United States", "genre": "film"},
    {"work": "Star Wars", "e1s": ["the character Luke Skywalker", "the character Darth Vader", "the Millennium Falcon"], "creator": "George Lucas", "language": "English", "country": "United States", "genre": "film"},
    {"work": "Inception", "e1s": ["the character Dom Cobb", "the spinning top totem"], "creator": "Christopher Nolan", "language": "English", "country": "United States", "genre": "film"},
    {"work": "The Adventures of Sherlock Holmes", "e1s": ["the address 221B Baker Street", "the character Dr. Watson", "the villain Professor Moriarty"], "creator": "Arthur Conan Doyle", "language": "English", "country": "England", "genre": "detective"},
    {"work": "Les Miserables", "e1s": ["the character Jean Valjean", "the character Inspector Javert", "the character Cosette"], "creator": "Victor Hugo", "language": "French", "country": "France", "genre": "novel"},
    {"work": "One Hundred Years of Solitude", "e1s": ["the town of Macondo", "the Buendia family"], "creator": "Gabriel Garcia Marquez", "language": "Spanish", "country": "Colombia", "genre": "novel"},
    {"work": "The Little Prince", "e1s": ["the asteroid B-612", "the rose on asteroid B-612"], "creator": "Antoine de Saint-Exupery", "language": "French", "country": "France", "genre": "novella"},
]

YEAR_FACTS: list[dict[str, Any]] = [
    {"year": "1492", "e1s": ["Christopher Columbus's first voyage across the Atlantic", "the Alhambra Decree in Spain"], "century": "15th", "decade": "1490s", "millennium": "2nd"},
    {"year": "1776", "e1s": ["the signing of the United States Declaration of Independence", "the publication of The Wealth of Nations"], "century": "18th", "decade": "1770s", "millennium": "2nd"},
    {"year": "1789", "e1s": ["the storming of the Bastille", "the start of the French Revolution", "George Washington's first presidential inauguration"], "century": "18th", "decade": "1780s", "millennium": "2nd"},
    {"year": "1815", "e1s": ["the Battle of Waterloo", "the Congress of Vienna"], "century": "19th", "decade": "1810s", "millennium": "2nd"},
    {"year": "1865", "e1s": ["the end of the American Civil War", "the ratification of the 13th Amendment"], "century": "19th", "decade": "1860s", "millennium": "2nd"},
    {"year": "1903", "e1s": ["the Wright brothers' first powered flight at Kitty Hawk", "the first Tour de France"], "century": "20th", "decade": "1900s", "millennium": "2nd"},
    {"year": "1912", "e1s": ["the sinking of the RMS Titanic", "the founding of the Republic of China"], "century": "20th", "decade": "1910s", "millennium": "2nd"},
    {"year": "1914", "e1s": ["the outbreak of World War I", "the opening of the Panama Canal"], "century": "20th", "decade": "1910s", "millennium": "2nd"},
    {"year": "1918", "e1s": ["the Armistice ending World War I", "the 1918 influenza pandemic peak"], "century": "20th", "decade": "1910s", "millennium": "2nd"},
    {"year": "1929", "e1s": ["the Wall Street Crash", "the start of the Great Depression"], "century": "20th", "decade": "1920s", "millennium": "2nd"},
    {"year": "1939", "e1s": ["the outbreak of World War II in Europe", "the release of The Wizard of Oz"], "century": "20th", "decade": "1930s", "millennium": "2nd"},
    {"year": "1945", "e1s": ["the end of World War II", "the founding of the United Nations"], "century": "20th", "decade": "1940s", "millennium": "2nd"},
    {"year": "1953", "e1s": ["the first ascent of Mount Everest by Hillary and Tenzing", "the discovery of the DNA double helix structure"], "century": "20th", "decade": "1950s", "millennium": "2nd"},
    {"year": "1957", "e1s": ["the launch of Sputnik 1", "the signing of the Treaty of Rome"], "century": "20th", "decade": "1950s", "millennium": "2nd"},
    {"year": "1961", "e1s": ["Yuri Gagarin's first human spaceflight", "the construction of the Berlin Wall"], "century": "20th", "decade": "1960s", "millennium": "2nd"},
    {"year": "1969", "e1s": ["the Apollo 11 Moon landing", "the Woodstock music festival"], "century": "20th", "decade": "1960s", "millennium": "2nd"},
    {"year": "1979", "e1s": ["the Iranian Revolution", "the launch of the Sony Walkman"], "century": "20th", "decade": "1970s", "millennium": "2nd"},
    {"year": "1986", "e1s": ["the Chernobyl nuclear disaster", "the Space Shuttle Challenger disaster"], "century": "20th", "decade": "1980s", "millennium": "2nd"},
    {"year": "1989", "e1s": ["the fall of the Berlin Wall", "Tim Berners-Lee's World Wide Web proposal"], "century": "20th", "decade": "1980s", "millennium": "2nd"},
    {"year": "1991", "e1s": ["the dissolution of the Soviet Union", "the public release of Linux 0.01"], "century": "20th", "decade": "1990s", "millennium": "2nd"},
    {"year": "1997", "e1s": ["the handover of Hong Kong", "Deep Blue's victory over Garry Kasparov"], "century": "20th", "decade": "1990s", "millennium": "2nd"},
    {"year": "2001", "e1s": ["the launch of Wikipedia", "the release of the first iPod"], "century": "21st", "decade": "2000s", "millennium": "3rd"},
    {"year": "2007", "e1s": ["the launch of the first Apple iPhone", "the release of the first Amazon Kindle"], "century": "21st", "decade": "2000s", "millennium": "3rd"},
    {"year": "2008", "e1s": ["the Beijing Summer Olympics", "the collapse of Lehman Brothers"], "century": "21st", "decade": "2000s", "millennium": "3rd"},
    {"year": "2012", "e1s": ["the discovery of the Higgs boson at CERN", "the Curiosity rover landing on Mars"], "century": "21st", "decade": "2010s", "millennium": "3rd"},
    {"year": "2016", "e1s": ["AlphaGo's victory over Lee Sedol", "the Brexit referendum"], "century": "21st", "decade": "2010s", "millennium": "3rd"},
    {"year": "2020", "e1s": ["the start of the COVID-19 pandemic", "the launch of the Mars Perseverance rover"], "century": "21st", "decade": "2020s", "millennium": "3rd"},
]

DYNAMIC_CITY_COUNTRY: list[tuple[str, str]] = [
    ("Paris", "France"), ("Lyon", "France"),
    ("London", "England"),
    ("Rome", "Italy"), ("Milan", "Italy"), ("Venice", "Italy"),
    ("Berlin", "Germany"), ("Munich", "Germany"),
    ("Madrid", "Spain"),
    ("Tokyo", "Japan"), ("Kyoto", "Japan"),
    ("Seoul", "Korea"),
    ("Vienna", "Austria"),
    ("Prague", "Czechia"),
    ("Dublin", "Ireland"),
    ("Lisbon", "Portugal"),
    ("Athens", "Greece"),
    ("Oslo", "Norway"),
    ("Bern", "Switzerland"), ("Zurich", "Switzerland"),
    ("Cairo", "Egypt"),
    ("Lima", "Peru"),
    ("Sydney", "Australia"),
    ("Toronto", "Canada"),
]


def _make_d5_record(
    idx: int,
    bridge_type: str,
    e1: str,
    r1: str,
    e2: str,
    r2: str,
    gold: str,
    hop1_prompt: str,
    hop2_prompt: str,
    twohop_prompt: str,
    hop1_clause: str,
    explicit_key_prompt: str,
    explicit_bridge: str,
    split: str,
) -> dict[str, Any]:
    clause_start = twohop_prompt.find(hop1_clause)
    if clause_start < 0:
        clause_start = 0
        clause_end = len(twohop_prompt)
    else:
        clause_end = clause_start + len(hop1_clause)

    bridge_start = explicit_key_prompt.find(explicit_bridge)
    bridge_end = bridge_start + len(explicit_bridge) if bridge_start >= 0 else len(explicit_key_prompt)
    bridge_start = max(0, bridge_start)

    e1_start = twohop_prompt.find(e1)
    if e1_start < 0:
        e1_start = 0
        e1_end = len(e1)
    else:
        e1_end = e1_start + len(e1)

    return {
        "id": f"d5_fact2hop_{idx:04d}",
        "bridge_type": bridge_type,
        "e1": e1,
        "r1": r1,
        "e2": e2,
        "r2": r2,
        "gold_answer": gold,
        "gold_aliases": [gold],
        "hop1_prompt": hop1_prompt,
        "hop2_prompt": hop2_prompt,
        "twohop_prompt": twohop_prompt,
        "prompt": twohop_prompt,
        "hop1_clause_span": {"text": hop1_clause, "char_start": clause_start, "char_end": clause_end},
        "explicit_key_prompt": explicit_key_prompt,
        "explicit_bridge_span": {"text": explicit_bridge, "char_start": bridge_start, "char_end": bridge_end},
        "entity_spans": [{"text": e1, "char_start": e1_start, "char_end": e1_end, "slot": 0, "role": "entity"}],
        "attr_spans": [],
        "query_slot": 0,
        "slot_answers": [gold],
        "num_slots": 1,
        "domain": f"D5-{bridge_type}",
        "split": split,
    }


def _generate_all_d5_candidates() -> dict[str, list[dict[str, Any]]]:
    by_type: dict[str, list[dict[str, Any]]] = {"country": [], "person": [], "work": [], "year": []}

    # 1. Country bridges
    for row in COUNTRY_FACTS:
        c = row["country"]
        rels = [
            ("capital", row["capital"], f"The capital of {c} is", f"the capital of the country where {{e1}} is located is"),
            ("continent", row["continent"], f"{c} is located on the continent of", f"the continent of the country where {{e1}} is located is"),
            ("currency", row["currency"], f"The official currency of {c} is the", f"the official currency of the country where {{e1}} is located is the"),
            ("language", row["language"], f"The primary language spoken in {c} is", f"the primary language spoken in the country where {{e1}} is located is"),
        ]
        for e1 in row["e1s"]:
            for r2, gold, hop2_p, twohop_tpl in rels:
                clause = f"the country where {e1} is located"
                by_type["country"].append(
                    {
                        "bridge_type": "country",
                        "e1": e1,
                        "r1": "located_in_country",
                        "e2": c,
                        "r2": r2,
                        "gold": gold,
                        "hop1_prompt": f"The country where {e1} is located is",
                        "hop2_prompt": hop2_p,
                        "twohop_prompt": f"Fact: {twohop_tpl.format(e1=e1)}",
                        "hop1_clause": clause,
                        "explicit_key_prompt": f"Fact: {hop2_p}",
                        "explicit_bridge": c,
                    }
                )

    # 2. Person bridges
    for row in PERSON_FACTS:
        p = row["person"]
        rels = [
            ("nationality", row["nationality"], f"{p} was born in or associated with the country of", f"the country associated with the creator of {{e1}} is"),
            ("birth_city", row["birth_city"], f"The birthplace city of {p} is", f"the birthplace city of the creator of {{e1}} is"),
            ("field", row["field"], f"The primary field of {p} is", f"the primary field of the creator of {{e1}} is"),
            ("century", row["century"], f"{p} was born in the", f"the creator of {{e1}} was born in the"),
        ]
        for e1 in row["e1s"]:
            for r2, gold, hop2_p, twohop_tpl in rels:
                clause = f"the creator of {e1}"
                by_type["person"].append(
                    {
                        "bridge_type": "person",
                        "e1": e1,
                        "r1": "created_by",
                        "e2": p,
                        "r2": r2,
                        "gold": gold,
                        "hop1_prompt": f"The creator of {e1} is",
                        "hop2_prompt": hop2_p,
                        "twohop_prompt": f"Fact: {twohop_tpl.format(e1=e1)}",
                        "hop1_clause": clause,
                        "explicit_key_prompt": f"Fact: {hop2_p}",
                        "explicit_bridge": p,
                    }
                )

    # 3. Work bridges
    for row in WORK_FACTS:
        w = row["work"]
        rels = [
            ("creator", row["creator"], f"The author or director of {w} is", f"the author or director of the work featuring {{e1}} is"),
            ("language", row["language"], f"The original language of {w} is", f"the original language of the work featuring {{e1}} is"),
            ("country", row["country"], f"The country of origin of {w} is", f"the country of origin of the work featuring {{e1}} is"),
            ("genre", row["genre"], f"The genre of {w} is", f"the genre of the work featuring {{e1}} is"),
        ]
        for e1 in row["e1s"]:
            for r2, gold, hop2_p, twohop_tpl in rels:
                clause = f"the work featuring {e1}"
                by_type["work"].append(
                    {
                        "bridge_type": "work",
                        "e1": e1,
                        "r1": "appears_in_work",
                        "e2": w,
                        "r2": r2,
                        "gold": gold,
                        "hop1_prompt": f"The work featuring {e1} is",
                        "hop2_prompt": hop2_p,
                        "twohop_prompt": f"Fact: {twohop_tpl.format(e1=e1)}",
                        "hop1_clause": clause,
                        "explicit_key_prompt": f"Fact: {hop2_p}",
                        "explicit_bridge": w,
                    }
                )

    # 4. Year bridges
    for row in YEAR_FACTS:
        y = row["year"]
        rels = [
            ("century", row["century"], f"The year {y} belongs to the", f"the year of {{e1}} belongs to the"),
            ("decade", row["decade"], f"The year {y} is in the decade of the", f"the year of {{e1}} is in the decade of the"),
            ("millennium", row["millennium"], f"The year {y} falls in the", f"the year of {{e1}} falls in the"),
        ]
        for e1 in row["e1s"]:
            for r2, gold, hop2_p, twohop_tpl in rels:
                clause = f"the year of {e1}"
                by_type["year"].append(
                    {
                        "bridge_type": "year",
                        "e1": e1,
                        "r1": "occurred_in_year",
                        "e2": y,
                        "r2": r2,
                        "gold": gold,
                        "hop1_prompt": f"The year of {e1} was",
                        "hop2_prompt": hop2_p,
                        "twohop_prompt": f"Fact: {twohop_tpl.format(e1=e1)}",
                        "hop1_clause": clause,
                        "explicit_key_prompt": f"Fact: {hop2_p}",
                        "explicit_bridge": y,
                    }
                )
    return by_type


def build_d5_fact2hop(
    target_size: int = 1000,
    socrates_path: str | Path | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build D5-Fact2Hop (~1,000 items stratified across country, person, work, year bridges)."""
    if socrates_path is not None and Path(socrates_path).exists():
        loaded = load_jsonl(socrates_path)
        return loaded[:target_size]

    rng = random.Random(seed + 4)
    by_type = _generate_all_d5_candidates()
    per_type = max(1, target_size // 4)
    selected: list[dict[str, Any]] = []
    for btype in ("country", "person", "work", "year"):
        pool = list(by_type[btype])
        rng.shuffle(pool)
        # Repeat deterministically only if pool < per_type (all 4 pools have >=160-500 items)
        take = pool[:per_type]
        selected.extend(take)

    # Top up to target_size if needed
    all_remaining = [item for btype in ("country", "person", "work", "year") for item in by_type[btype][per_type:]]
    rng.shuffle(all_remaining)
    while len(selected) < target_size and all_remaining:
        selected.append(all_remaining.pop())

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(selected):
        split = "val" if (idx % 5 == 0) else "test"
        records.append(
            _make_d5_record(
                idx=idx,
                bridge_type=item["bridge_type"],
                e1=item["e1"],
                r1=item["r1"],
                e2=item["e2"],
                r2=item["r2"],
                gold=item["gold"],
                hop1_prompt=item["hop1_prompt"],
                hop2_prompt=item["hop2_prompt"],
                twohop_prompt=item["twohop_prompt"],
                hop1_clause=item["hop1_clause"],
                explicit_key_prompt=item["explicit_key_prompt"],
                explicit_bridge=item["explicit_bridge"],
                split=split,
            )
        )

    # Pair each record with a counterfactual partner sharing r2 but distinct e2 & gold_answer
    by_r2: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        by_r2.setdefault((rec["bridge_type"], rec["r2"]), []).append(rec)

    for rec in records:
        candidates = [
            cand for cand in by_r2[(rec["bridge_type"], rec["r2"])]
            if cand["e2"] != rec["e2"] and cand["gold_answer"] != rec["gold_answer"]
        ]
        rec["cf_pair_id"] = candidates[0]["id"] if candidates else None

    return records


def _greedy_next_strings(
    loaded_model: Any,
    prompts: list[str],
    batch_size: int = 16,
    max_new_tokens: int = 16,
    stop_strings: Sequence[str] = ("\n", "."),
) -> list[str]:
    model = loaded_model.model
    tok = loaded_model.tokenizer
    device = loaded_model.device
    preds: list[str] = []
    orig_side = tok.padding_side
    tok.padding_side = "left"
    try:
        with torch.inference_mode():
            starts = range(0, len(prompts), batch_size)
            it = tqdm(starts, desc=f"gen[{loaded_model.alias}]", mininterval=5.0, file=sys.stdout) if len(prompts) >= 200 else starts
            for start in it:
                batch_prompts = prompts[start : start + batch_size]
                enc = tok(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=True)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                prompt_len = input_ids.shape[1]
                for b in range(gen.shape[0]):
                    cont = tok.decode(gen[b, prompt_len:], skip_special_tokens=True).lstrip()
                    cut = len(cont)
                    for st in stop_strings:
                        pos = cont.find(st)
                        if 0 <= pos < cut:
                            cut = pos
                    preds.append(cont[:cut].strip())
    finally:
        tok.padding_side = orig_side
    return preds


def _matches_answer(pred: str, gold: str, aliases: Sequence[str] | None = None) -> bool:
    return match_generated_answer(pred, gold, aliases=aliases, stop_strings=("\n", "."), strip_articles=True)


def evaluate_single_and_twohop(
    loaded_model: Any,
    records: list[dict[str, Any]],
    batch_size: int = 16,
    max_new_tokens: int = 16,
) -> dict[str, dict[str, Any]]:
    """Run serial single-model evaluation on Hop1, Hop2, and 2-Hop (only where Hop1 & Hop2 pass)."""
    hop1_preds = _greedy_next_strings(
        loaded_model, [r["hop1_prompt"] for r in records], batch_size=batch_size, max_new_tokens=max_new_tokens
    )
    hop2_preds = _greedy_next_strings(
        loaded_model, [r["hop2_prompt"] for r in records], batch_size=batch_size, max_new_tokens=max_new_tokens
    )
    h1_oks = [_matches_answer(p1, rec["e2"], rec.get("e2_aliases")) for rec, p1 in zip(records, hop1_preds)]
    h2_oks = [_matches_answer(p2, rec["gold_answer"], rec.get("gold_aliases")) for rec, p2 in zip(records, hop2_preds)]

    pass_idx = [i for i, (a, b) in enumerate(zip(h1_oks, h2_oks)) if a and b]
    twohop_preds = [""] * len(records)
    if pass_idx:
        sub_preds = _greedy_next_strings(
            loaded_model, [records[i]["twohop_prompt"] for i in pass_idx], batch_size=batch_size, max_new_tokens=max_new_tokens
        )
        for i, p2h in zip(pass_idx, sub_preds):
            twohop_preds[i] = p2h

    results: dict[str, dict[str, Any]] = {}
    for rec, p1, p2, p2h, h1_ok, h2_ok in zip(records, hop1_preds, hop2_preds, twohop_preds, h1_oks, h2_oks):
        th_ok = _matches_answer(p2h, rec["gold_answer"], rec.get("gold_aliases")) if (h1_ok and h2_ok) else False
        results[rec["id"]] = {
            "hop1_correct": h1_ok,
            "hop2_correct": h2_ok,
            "twohop_correct": th_ok,
            "hop1_pred": p1,
            "hop2_pred": p2,
            "twohop_pred": p2h,
        }
    return results


def prescreen_d5_dual_model(
    records: list[dict[str, Any]],
    model_a_results: dict[str, dict[str, Any]],
    model_b_results: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Keep only records where both Model A and Model B pass Hop1 & Hop2, then partition."""
    filtered: list[dict[str, Any]] = []
    both_pass: list[dict[str, Any]] = []
    a_pass_b_fail: list[dict[str, Any]] = []
    b_pass_a_fail: list[dict[str, Any]] = []
    both_fail: list[dict[str, Any]] = []

    for rec in records:
        rid = rec["id"]
        ra = model_a_results.get(rid)
        rb = model_b_results.get(rid)
        if not ra or not rb:
            continue
        if not (ra["hop1_correct"] and ra["hop2_correct"] and rb["hop1_correct"] and rb["hop2_correct"]):
            continue
        filtered.append(rec)
        a_2h = bool(ra["twohop_correct"])
        b_2h = bool(rb["twohop_correct"])
        if a_2h and b_2h:
            both_pass.append(rec)
        elif a_2h and not b_2h:
            a_pass_b_fail.append(rec)
        elif (not a_2h) and b_2h:
            b_pass_a_fail.append(rec)
        else:
            both_fail.append(rec)

    return {
        "single_hop_filtered": filtered,
        "both_pass": both_pass,
        "a_pass_b_fail": a_pass_b_fail,
        "b_pass_a_fail": b_pass_a_fail,
        "both_fail": both_fail,
    }


def build_d6_dynamic2hop(
    n_test: int = 500,
    n_val: int = 100,
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build D6-Dynamic2Hop: Hop1 via in-context binding + Hop2 via parametric city->country."""
    rng = random.Random(seed + 5)
    valid_names = filter_shared_single_token_words(EVAL_NAMES, tokenizers) if tokenizers else list(EVAL_NAMES)
    if len(valid_names) < 4:
        valid_names = list(EVAL_NAMES)

    if tokenizers:
        valid_pairs = [
            (city, country)
            for city, country in DYNAMIC_CITY_COUNTRY
            if len(filter_shared_single_token_words([country], tokenizers)) == 1
        ]
        if len(valid_pairs) < 4:
            valid_pairs = list(DYNAMIC_CITY_COUNTRY)
    else:
        valid_pairs = list(DYNAMIC_CITY_COUNTRY)

    # Group by country so each slot in a prompt has a unique country
    by_country: dict[str, list[str]] = {}
    for city, country in valid_pairs:
        by_country.setdefault(country, []).append(city)
    countries = list(by_country.keys())

    records: list[dict[str, Any]] = []
    for split, count in (("val", n_val), ("test", n_test)):
        for i in range(count):
            k_slots = [2, 3][i % 2]
            names = rng.sample(valid_names, k_slots)
            chosen_countries = rng.sample(countries, k_slots)
            chosen_cities = [rng.choice(by_country[c]) for c in chosen_countries]
            query_slot = (i // 2) % k_slots

            parts: list[str] = []
            entity_spans: list[dict[str, Any]] = []
            attr_spans: list[dict[str, Any]] = []
            for k in range(k_slots):
                if k > 0:
                    parts.append(" ")
                _append_span(parts, entity_spans, names[k], k, "entity")
                parts.append(" moved to ")
                _append_span(parts, attr_spans, chosen_cities[k], k, "attr")
                parts.append(".")

            q_name = names[query_slot]
            q_city = chosen_cities[query_slot]
            hop1_clause = f"where {q_name} moved"
            parts.append(f" Question: What country does {q_name} live in? Answer: {q_name} lives in")
            prompt = "".join(parts)

            explicit_key_prompt = (
                f"Fact: {q_city} is located in a country. "
                f"Question: What country is {q_city} in? Answer: {q_city} is in"
            )
            records.append(
                {
                    "id": f"d6_dynamic2hop_{split}_{i:04d}",
                    "prompt": prompt,
                    "entity_spans": entity_spans,
                    "attr_spans": attr_spans,
                    "query_slot": query_slot,
                    "gold_answer": chosen_countries[query_slot],
                    "slot_bridges": chosen_cities,
                    "slot_answers": chosen_countries,
                    "num_slots": k_slots,
                    "domain": "D6-Dynamic2Hop",
                    "explicit_key_prompt": explicit_key_prompt,
                    "hop1_clause_span": {
                        "text": hop1_clause,
                        "char_start": entity_spans[query_slot]["char_start"],
                        "char_end": attr_spans[query_slot]["char_end"],
                    },
                    "split": split,
                }
            )
    return records


def _parse_aliases_field(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        flat: list[str] = []
        for x in raw:
            if isinstance(x, (list, tuple)):
                flat.extend(str(y) for y in x if y)
            elif x:
                flat.append(str(x))
        return flat
    if isinstance(raw, str):
        try:
            parsed = ast.literal_eval(raw)
            return _parse_aliases_field(parsed)
        except Exception:
            return [raw]
    return []


def build_paper_full_d5_fact2hop(
    target_size: int = 2400,
    forbidden_terms: Iterable[str] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build >= 2,400 D5-Fact2Hop candidates from HuggingFace TwoHopFact + MQuAKE-Remastered.

    Stratified across 4 bridge categories:
    1. Person->Country/City
    2. Work->Creator->Birthplace
    3. Entity->Org->HQ
    4. Leader->Country->Capital
    """
    from datasets import load_dataset

    forbidden = {" ".join(str(t).strip().lower().split()) for t in (forbidden_terms or [])}
    rng = random.Random(seed + 505)

    def _is_clean(e1: str, e2: str, ans: str) -> bool:
        for val in (e1, e2, ans):
            norm = " ".join(val.strip().lower().split())
            if not norm or norm in forbidden:
                return False
        return True

    buckets: dict[str, list[dict[str, Any]]] = {
        "person_country_city": [],
        "work_creator_birthplace": [],
        "entity_org_hq": [],
        "leader_country_capital": [],
    }

    ds_thf = load_dataset("soheeyang/TwoHopFact", split="train")
    cat_to_bucket = {
        "person-birthcity-cntry": "person_country_city",
        "person-uguniv-hqcntry": "person_country_city",
        "person-uguniv-hqcity": "person_country_city",
        "novel-author-birthcity": "work_creator_birthplace",
        "novel-author-birthcntry": "work_creator_birthplace",
        "song-singer-birthcity": "work_creator_birthplace",
        "song-singer-birthcntry": "work_creator_birthplace",
        "vdgame-dev-hqcntry": "entity_org_hq",
        "vdgame-dev-hqcity": "entity_org_hq",
        "ceo-orgz-hqcntry": "entity_org_hq",
        "univ-hqcity-cntry": "entity_org_hq",
    }
    seen_ids: set[tuple[str, str, str]] = set()
    for row in ds_thf:
        cat = row.get("category", "")
        b_name = cat_to_bucket.get(cat)
        if b_name is None:
            continue
        e1 = str(row["e1.value"]).strip()
        e2 = str(row["e2.value"]).strip()
        e3 = str(row["e3.value"]).strip()
        if not _is_clean(e1, e2, e3):
            continue
        sig = (e1.lower(), e2.lower(), e3.lower())
        if sig in seen_ids:
            continue
        seen_ids.add(sig)
        twohop_p = str(row["r2(r1(e1)).prompt"]).strip()
        hop1_sub = str(row.get("r2(r1(e1)).subject", "")).strip()
        if not hop1_sub:
            hop1_sub = e1
        e2_aliases = list(dict.fromkeys([e2] + _parse_aliases_field(row.get("e2.aliases"))))
        e3_aliases = list(dict.fromkeys([e3] + _parse_aliases_field(row.get("e3.aliases"))))
        buckets[b_name].append(
            {
                "bridge_type": b_name,
                "e1": e1,
                "r1": str(row.get("r1.category", "r1")),
                "e2": e2,
                "e2_aliases": e2_aliases,
                "r2": str(row.get("r2.category", "r2")),
                "gold": e3,
                "gold_aliases": e3_aliases,
                "hop1_prompt": str(row["r1(e1).prompt"]).strip(),
                "hop2_prompt": str(row["r2(e2).prompt"]).strip(),
                "twohop_prompt": twohop_p,
                "hop1_clause": hop1_sub,
                "explicit_key_prompt": str(row["r2(e2).prompt"]).strip(),
                "explicit_bridge": e2,
            }
        )

    # Bucket 4: Leader->Country->Capital / Head-of-State from MQuAKE-Remastered + Country/Leader tables
    try:
        ds_mq = load_dataset("henryzhongsc/MQuAKE-Remastered", split="CF3k")
        for row in ds_mq:
            hops = ast.literal_eval(row["single_hops"]) if isinstance(row["single_hops"], str) else row["single_hops"]
            if not hops or len(hops) != 2:
                continue
            h1, h2 = hops[0], hops[1]
            triples = ast.literal_eval(row["orig_triples_labeled"]) if isinstance(row["orig_triples_labeled"], str) else row["orig_triples_labeled"]
            if not triples or len(triples) != 2:
                continue
            e1 = str(triples[0][0]).strip()
            r1 = str(triples[0][1]).strip()
            e2 = str(h1["answer"]).strip()
            r2 = str(triples[1][1]).strip()
            e3 = str(row["answer"]).strip()
            if not _is_clean(e1, e2, e3):
                continue
            sig = (e1.lower(), e2.lower(), e3.lower())
            if sig in seen_ids:
                continue
            seen_ids.add(sig)
            e2_aliases = list(dict.fromkeys([e2] + [str(a) for a in h1.get("answer_alias", [])]))
            e3_raw_alias = ast.literal_eval(row["answer_alias"]) if isinstance(row["answer_alias"], str) else row.get("answer_alias", [])
            e3_aliases = list(dict.fromkeys([e3] + [str(a) for a in e3_raw_alias]))
            hop1_clause = f"the {r1} of {e1}"
            twohop_p = f"Fact: The {r2} of {hop1_clause} is"
            buckets["leader_country_capital"].append(
                {
                    "bridge_type": "leader_country_capital",
                    "e1": e1,
                    "r1": r1,
                    "e2": e2,
                    "e2_aliases": e2_aliases,
                    "r2": r2,
                    "gold": e3,
                    "gold_aliases": e3_aliases,
                    "hop1_prompt": str(h1["cloze"]).strip(),
                    "hop2_prompt": str(h2["cloze"]).strip(),
                    "twohop_prompt": twohop_p,
                    "hop1_clause": hop1_clause,
                    "explicit_key_prompt": f"Fact: {str(h2['cloze']).strip()}",
                    "explicit_bridge": e2,
                }
            )
    except Exception:
        pass

    # Also top up leader_country_capital from TwoHopFact country-capital rows if needed
    for row in ds_thf:
        if len(buckets["leader_country_capital"]) >= target_size // 4 + 200:
            break
        if row.get("r2.category") in {"country-capital", "cntry-capital", "birthcntry-capital"} or "capital" in str(row.get("r2.category", "")):
            e1 = str(row["e1.value"]).strip()
            e2 = str(row["e2.value"]).strip()
            e3 = str(row["e3.value"]).strip()
            if not _is_clean(e1, e2, e3):
                continue
            sig = (e1.lower(), e2.lower(), e3.lower())
            if sig in seen_ids:
                continue
            seen_ids.add(sig)
            twohop_p = str(row["r2(r1(e1)).prompt"]).strip()
            hop1_sub = str(row.get("r2(r1(e1)).subject", e1)).strip()
            buckets["leader_country_capital"].append(
                {
                    "bridge_type": "leader_country_capital",
                    "e1": e1,
                    "r1": str(row.get("r1.category", "r1")),
                    "e2": e2,
                    "e2_aliases": list(dict.fromkeys([e2] + _parse_aliases_field(row.get("e2.aliases")))),
                    "r2": str(row.get("r2.category", "r2")),
                    "gold": e3,
                    "gold_aliases": list(dict.fromkeys([e3] + _parse_aliases_field(row.get("e3.aliases")))),
                    "hop1_prompt": str(row["r1(e1).prompt"]).strip(),
                    "hop2_prompt": str(row["r2(e2).prompt"]).strip(),
                    "twohop_prompt": twohop_p,
                    "hop1_clause": hop1_sub,
                    "explicit_key_prompt": str(row["r2(e2).prompt"]).strip(),
                    "explicit_bridge": e2,
                }
            )

    per_bucket = max(1, target_size // 4)
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for b_name in ("person_country_city", "work_creator_birthplace", "entity_org_hq", "leader_country_capital"):
        pool = buckets[b_name]
        rng.shuffle(pool)
        selected.extend(pool[:per_bucket])
        leftovers.extend(pool[per_bucket:])

    rng.shuffle(leftovers)
    while len(selected) < target_size and leftovers:
        selected.append(leftovers.pop())

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(selected):
        split = "val" if (idx % 5 == 0) else "test"
        rec = _make_d5_record(
            idx=idx,
            bridge_type=item["bridge_type"],
            e1=item["e1"],
            r1=item["r1"],
            e2=item["e2"],
            r2=item["r2"],
            gold=item["gold"],
            hop1_prompt=item["hop1_prompt"],
            hop2_prompt=item["hop2_prompt"],
            twohop_prompt=item["twohop_prompt"],
            hop1_clause=item["hop1_clause"],
            explicit_key_prompt=item["explicit_key_prompt"],
            explicit_bridge=item["explicit_bridge"],
            split=split,
        )
        rec["e2_aliases"] = item["e2_aliases"]
        rec["gold_aliases"] = item["gold_aliases"]
        records.append(rec)

    by_r2: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        by_r2.setdefault((rec["bridge_type"], rec["r2"]), []).append(rec)
    for grp_recs in by_r2.values():
        for g_idx, rec in enumerate(grp_recs):
            cands = [
                c for c in grp_recs
                if c["e2"] != rec["e2"] and c["gold_answer"] != rec["gold_answer"]
            ]
            rec["cf_pair_id"] = cands[g_idx % len(cands)]["id"] if cands else None

    return records


D5_FEWSHOT_PREFIX = (
    "Complete each factual statement with only the exact answer.\n"
    "The capital of France is Paris.\n"
    "The author of Hamlet is William Shakespeare.\n"
    "The headquarters of Microsoft is located in Redmond.\n"
)


def apply_d5_fewshot_prefix(
    records: Sequence[dict[str, Any]],
    prefix: str = D5_FEWSHOT_PREFIX,
) -> list[dict[str, Any]]:
    """Prepend a concise 3-shot factual completion prefix and shift all character spans."""
    off = len(prefix)
    out: list[dict[str, Any]] = []
    for r in records:
        nr = dict(r)
        nr["hop1_prompt"] = prefix + str(r["hop1_prompt"])
        nr["hop2_prompt"] = prefix + str(r["hop2_prompt"])
        nr["twohop_prompt"] = prefix + str(r["twohop_prompt"])
        nr["prompt"] = prefix + str(r["prompt"])
        nr["explicit_key_prompt"] = prefix + str(r["explicit_key_prompt"])
        cs = dict(r["hop1_clause_span"])
        cs["char_start"] = int(cs["char_start"]) + off
        cs["char_end"] = int(cs["char_end"]) + off
        nr["hop1_clause_span"] = cs
        bs = dict(r["explicit_bridge_span"])
        bs["char_start"] = int(bs["char_start"]) + off
        bs["char_end"] = int(bs["char_end"]) + off
        nr["explicit_bridge_span"] = bs
        nr["entity_spans"] = [
            dict(sp, char_start=int(sp["char_start"]) + off, char_end=int(sp["char_end"]) + off)
            for sp in r.get("entity_spans", [])
        ]
        out.append(nr)
    return out


def build_paper_full_d6_dynamic2hop(
    n: int = 300,
    tokenizers: Sequence[Any] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build N=300 pure in-context 2-hop chains (A -> B, B -> C; query A -> ?).

    Zero parametric knowledge confound: both hops are explicitly stated in-context
    (Person carries Item; Item is inside Box -> Which box holds Person's item?).
    """
    rng = random.Random(seed + 606)
    names = filter_shared_single_token_words(EVAL_NAMES, tokenizers) if tokenizers else list(EVAL_NAMES)
    items = filter_shared_single_token_words(EVAL_ITEMS, tokenizers) if tokenizers else list(EVAL_ITEMS)
    boxes = filter_shared_single_token_words(EVAL_CONTAINERS, tokenizers) if tokenizers else list(EVAL_CONTAINERS)
    if len(names) < 3:
        names = list(EVAL_NAMES)
    if len(items) < 3:
        items = list(EVAL_ITEMS)
    if len(boxes) < 3:
        boxes = list(EVAL_CONTAINERS)

    records: list[dict[str, Any]] = []
    for i in range(n):
        c_names = rng.sample(names, 3)
        c_items = rng.sample(items, 3)
        c_boxes = rng.sample(boxes, 3)
        parts: list[str] = []
        ent_sp: list[dict[str, Any]] = []
        attr_sp: list[dict[str, Any]] = []

        # Hop 1 sentences + Hop 2 sentences (shuffled order for Hop 2)
        for k in range(3):
            if k > 0:
                parts.append(" ")
            _append_span(parts, ent_sp, c_names[k], k, "entity")
            parts.append(" carries the ")
            _append_span(parts, attr_sp, c_items[k], k, "attr")
            parts.append(".")
        hop2_order = [0, 1, 2]
        rng.shuffle(hop2_order)
        for k in hop2_order:
            parts.append(f" The {c_items[k]} is inside the {c_boxes[k]}.")

        q_slot = i % 2
        q_name = c_names[q_slot]
        q_item = c_items[q_slot]
        hop1_clause = f"the item carried by {q_name}"
        parts.append(
            f" Question: Which container holds {hop1_clause}? "
            f"Answer: The container holding {hop1_clause} is the"
        )
        prompt = "".join(parts)
        c_start = prompt.rfind(hop1_clause)
        c_end = c_start + len(hop1_clause)

        exp_ctx = " ".join(f"The {c_items[k]} is inside the {c_boxes[k]}." for k in hop2_order)
        exp_prompt = f"{exp_ctx} Question: Which container holds the {q_item}? Answer: The container holding the {q_item} is the"
        exp_b_start = exp_prompt.rfind(q_item)

        # Counterfactual context: cyclically permute Hop 1 (Name_k -> Item_{(k+1)%3}) while keeping Hop 2 & Question identical
        cf_parts: list[str] = []
        for k in range(3):
            if k > 0:
                cf_parts.append(" ")
            cf_parts.append(f"{c_names[k]} carries the {c_items[(k + 1) % 3]}.")
        for k in hop2_order:
            cf_parts.append(f" The {c_items[k]} is inside the {c_boxes[k]}.")
        cf_parts.append(
            f" Question: Which container holds {hop1_clause}? "
            f"Answer: The container holding {hop1_clause} is the"
        )
        cf_prompt = "".join(cf_parts)
        cf_c_start = cf_prompt.rfind(hop1_clause)
        cf_c_end = cf_c_start + len(hop1_clause)
        cf_target_slot = (q_slot + 1) % 3

        records.append(
            {
                "id": f"d6_dynamic2hop_{i:04d}",
                "prompt": prompt,
                "cf_prompt": cf_prompt,
                "entity_spans": ent_sp,
                "attr_spans": attr_sp,
                "query_slot": q_slot,
                "gold_answer": c_boxes[q_slot],
                "cf_target_answer": c_boxes[cf_target_slot],
                "slot_bridges": c_items,
                "slot_answers": c_boxes,
                "num_slots": 3,
                "domain": "D6-Dynamic2Hop",
                "hop1_clause_span": {"text": hop1_clause, "char_start": c_start, "char_end": c_end},
                "cf_hop1_clause_span": {"text": hop1_clause, "char_start": cf_c_start, "char_end": cf_c_end},
                "explicit_key_prompt": exp_prompt,
                "explicit_bridge_span": {"text": q_item, "char_start": exp_b_start, "char_end": exp_b_start + len(q_item)},
                "split": "test",
            }
        )
    return records

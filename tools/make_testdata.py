"""Generate test PDFs for E2E verification of the Rust PDF search.

Two bodies of data:
  1. `testdata/*.pdf`          - original smoke-test PDFs (invoice, ML report, notes)
  2. `testdata/rerank_corpus/` - hybrid retrieval + rerank acceptance corpus,
     with `queries.json` (10 labeled query -> target PDF pairs). Each topic
     cluster contains two deep-content EN docs, one deep-content EL doc, and one
     keyword-bag "TOC/glossary" distractor (the classic kNN failure mode: a
     spurious high-similarity chunk promotes the wrong PDF - spec §1.2).
"""
import os
import json
import textwrap

import fitz  # PyMuPDF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "testdata")
CORPUS = os.path.join(OUT, "rerank_corpus")
os.makedirs(OUT, exist_ok=True)
os.makedirs(CORPUS, exist_ok=True)

LINE_WIDTH = 68  # chars before insert_text starts clipping at fontsize 11

# PyMuPDF's default font (Helvetica) is Latin-only: Greek text would be stored
# without a Unicode mapping and extract as placeholder glyphs (·). Use a TTF
# font with Greek coverage when one is available on this host.
GREEK_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arialuni.ttf",
]
_greek_font_path = next((p for p in GREEK_FONT_CANDIDATES if os.path.exists(p)), None)
if _greek_font_path:
    print("using Greek-capable font:", _greek_font_path)
else:
    print("WARNING: no Greek-capable font found; Greek docs will extract as dots")


def write_pdf(path, paragraphs):
    doc = fitz.open()
    page = doc.new_page()
    fontname = "helv"
    if _greek_font_path:
        fontname = "greekf"
        page.insert_font(fontname=fontname, fontfile=_greek_font_path)
    y = 72
    for para in paragraphs:
        for line in textwrap.wrap(para, width=LINE_WIDTH) or [""]:
            page.insert_text((72, y), line, fontsize=11, fontname=fontname)
            y += 18
        y += 6
    doc.save(path)
    doc.close()
    print("wrote", os.path.relpath(path, OUT))

DOCS = {
    "invoice_alpha.pdf": [
        "INVOICE #2026-0117",
        "Acme Consulting LLC",
        "Bill to: Globex Corporation",
        "Line items:",
        "  - Software architecture review: $4,500.00",
        "  - Database tuning workshop: $2,250.00",
        "  - On-site training day: $1,800.00",
        "Total amount due: $8,550.00",
        "Payment terms: net-30, wire transfer accepted.",
        "Thank you for your business.",
    ],
    "machine_learning_report.pdf": [
        "Quarterly machine learning research report",
        "We evaluated the BGE-M3 embedding model on retrieval tasks.",
        "Transformers with bidirectional encoders achieve strong recall.",
        "Training data augmentation improved the dense retrieval pipeline.",
        "Vector search over 100k chunks takes under 50 milliseconds.",
        "Recommendation: switch to int8 quantization to halve memory.",
        "Next quarter we will test flash attention and diffusion LLMs.",
    ],
    "project_notes.pdf": [
        "Team meeting notes - 2026-05-04",
        "Present: Alice, Bob, Carol, Dave.",
        "Decision: move the PDF search service to a two-process design.",
        "A hotkey watcher stays resident; the main app loads the model once.",
        "Action: Carol updates the README; Dave benchmarks the CLI.",
        "Reminder: deploy the release build to the staging machine.",
    ],
}

for name, lines in DOCS.items():
    write_pdf(os.path.join(OUT, name), lines)

# ---- 2. rerank corpus: deep-content documents (the actual targets) -----------

DEEP = {
    "solar_pv_systems.pdf": [
        "Rooftop photovoltaic systems convert sunlight into direct current electricity.",
        "Sizing begins with the roof's usable area and the module's nominal power rating.",
        "A common rule of thumb is 1 kWp per 6-8 m2 of unobstructed south-facing roof.",
        "Inverters should be matched to about 1.1x the array's peak power to handle clipping losses.",
        "Shading analysis matters: even 10% shade on a single string can cut its output disproportionately.",
        "After sizing, verify the DC/AC ratio and maximum input voltage against the inverter datasheet.",
    ],
    "solar_storage.pdf": [
        "Off-grid systems usually pair solar panels with a battery bank sized for two to three days of autonomy.",
        "Lead-acid batteries tolerate deep discharges poorly; keep depth of discharge near 50%.",
        "Lithium iron phosphate chemistry allows 80-90% depth of discharge and a longer cycle life.",
        "Round-trip efficiency of LiFePO4 is typically 92-95%, versus 75-85% for flooded lead-acid.",
        "A charge controller must limit bulk and float voltages to match the chosen chemistry.",
        "Battery capacity is often measured in kilowatt-hours (kWh) at the 20-hour discharge rate.",
    ],
    "el_ananeosi_energeia.pdf": [
        "Η Ελλάδα έχει θέσει στόχο να διπλασιάσει την εγκατεστημένη ισχύ ΑΠΕ έως το 2030.",
        "Η αντιστάθμιση ενέργειας (net metering) επιτρέπει στους καταναλωτές να συμψηφίζουν την παραγωγή τους.",
        "Οι οικιακοί φωτοβολταϊκοί σταθμοί έως 10,8 kW εντάσσονται σε απλοποιημένη διαδικασία αδειοδότησης.",
        "Το Υπουργείο Ενέργειας επιδοτεί αποθήκευση με μπαταρίες για νοικοκυριά.",
        "Τα συστήματα παρακολούθησης δείχνουν σε πραγματικό χρόνο την παραγωγή κάθε σταθμού.",
    ],
    "db_fts_vs_knn.pdf": [
        "Full-text search (FTS5) excels at exact term matching: it answers where a word occurs instantly.",
        "BM25 scoring orders matches by term frequency and inverse document frequency.",
        "Vector search finds semantically related text even with zero shared terms.",
        "The practical recipe is hybrid retrieval: run both and fuse the ranked lists.",
        "Reciprocal rank fusion weights each list by position rather than raw score.",
        "For a 50k-chunk corpus both retrievers finish in well under 150 ms.",
    ],
    "db_b_tree_notes.pdf": [
        "The B-tree keeps keys sorted and balances automatically as rows are inserted and deleted.",
        "Each node stores up to N keys; when full, it splits into two nodes with a median moved upward.",
        "Higher fan-out means shallower trees: a 4-level tree with fan-out 200 addresses billions of records.",
        "Leaf pages hold the actual row references, so point lookups cost O(log n) page reads.",
        "The engine merges adjacent underflow pages to maintain height invariants.",
        "Prefix compression and page fill factors reduce storage and cache misses.",
    ],
    "el_katatasi_vasis_dedomenon.pdf": [
        "Ο ευρετηριασμός βάσεων δεδομένων επιταχύνει τα ερωτήματα με αντάλλαγμα χώρο αποθήκευσης.",
        "Ένα ευρετήριο B-tree επιτρέπει αναζήτηση σε O(log n) προσπελάσεις σελίδων.",
        "Στην PostgreSQL, ένα μερικό ευρετήριο καταχωρεί μόνο σειρές που πληρούν μια συνθήκη.",
        "Η επιλογή μεταξύ ευρετηρίου και πλήρους σάρωσης εξαρτάται από την επιλεκτικότητα του ερωτήματος.",
        "Οι ένθετοι κόμβοι μειώνουν τον αριθμό σελίδων που φορτώνονται στη μνήμη.",
    ],
    "sec_zero_trust.pdf": [
        "Zero trust assumes no implicit trust for any user or device, inside or outside the perimeter.",
        "Every access request is authenticated, authorized, and encrypted before it is granted.",
        "Micro-segmentation isolates workloads so a compromised host cannot roam laterally.",
        "Identity verification uses multi-factor authentication and device posture checks.",
        "Policy decisions are made continuously, not once at login time.",
        "Logs feed an analytics pipeline that revokes sessions when anomaly scores spike.",
    ],
    "sec_tls_handshake.pdf": [
        "TLS 1.3 uses a single round trip for the full handshake on a fresh connection.",
        "The client sends a ClientHello with supported cipher suites and key-share candidates.",
        "The server replies with ServerHello, its certificate, and its chosen key share.",
        "Both sides derive session keys via HKDF from the shared Elliptic Curve secret.",
        "A short Finished message authenticates everything exchanged so far.",
        "Resumption uses pre-shared keys to skip the certificate exchange on later connections.",
    ],
    "stats_adaptive_trials.pdf": [
        "Adaptive designs let trial planners modify arms or sample size while data accumulate.",
        "An interim analysis can drop a poorly performing treatment arm early.",
        "Alpha spending functions preserve the overall type I error across looks.",
        "Bayesian adaptive methods update posterior probabilities after each enrollment block.",
        "The protocol must pre-specify adaptation rules to keep the analysis credible.",
        "Operational risks include drift in baseline covariates across adaptation points.",
    ],
    "stats_survival_km.pdf": [
        "The Kaplan-Meier estimator computes survival probability from censored follow-up data.",
        "Time is divided at each observed event; survival drops by a step at that instant.",
        "Censoring occurs when a patient leaves the study before the event of interest.",
        "The log-rank test compares two survival curves without assuming a parametric form.",
        "Median survival is the time at which the KM curve crosses 50% probability.",
        "Confidence bands widen where few patients remain under observation.",
    ],
    "el_statistiki_ereyna.pdf": [
        "Οι κλινικές μελέτες εκτιμούν την αποτελεσματικότητα μιας θεραπείας σε ανθρώπους.",
        "Η τυχαιοποίηση κατανέμει τους συμμετέχοντες σε ομάδες χωρίς μεροληψία.",
        "Το διάστημα εμπιστοσύνης 95% περιγράφει την αβεβαιότητα της εκτίμησης.",
        "Ο έλεγχος υποθέσεων ελέγχει αν η διαφορά μεταξύ ομάδων είναι στατιστικά σημαντική.",
        "Η ανάλυση επιβίωσης χρησιμοποιεί την καμπύλη Kaplan-Meier όταν υπάρχουν λογοκριμένες παρατηρήσεις.",
        "Τα προ-καθορισμένα τελικά σημεία αποτρέπουν την επιλεκτική αναφορά αποτελεσμάτων.",
    ],
}

# Keyword-bag distractors (glossary/TOC style: many on-topic words, no depth).
NOISE = {
    "solar_toc_noise.pdf": [
        "TABLE OF CONTENTS — Solar Handbook",
        "1. Photovoltaic cells · silicon wafers · mono vs polycrystalline",
        "2. Inverter selection · string inverters · microinverters · power optimizers",
        "3. Panel efficiency · PERC · bifacial · temperature coefficient",
        "4. Grid tie · net metering · feed-in tariffs · export limits",
        "5. Battery bank · AGM · gel · lithium NMC · LiFePO4",
        "6. Charge controller · MPPT · PWM · bulk and float voltage",
        "7. Solar irradiance · GHI · DNI · PVGIS data",
        "8. Roof mounts · rail systems · ballast · wind load",
        "9. Sizing formulas · kWp · kWh/day · autonomy days",
        "10. Maintenance · cleaning · monitoring · degradation rates",
    ],
    "db_glossary_noise.pdf": [
        "INDEX GLOSSARY — Database Systems",
        "B-tree · B+tree · hash index · inverted index · FTS5 · BM25 · tf-idf",
        "covering index · composite index · partial index · expression index",
        "clustering · heap · page · fill factor · vacuum · autovacuum",
        "query planner · selectivity · cardinality · EXPLAIN · cost model",
        "vector search · kNN · HNSW · IVF · PQ · quantization · recall@10",
        "concurrency · MVCC · locking · deadlock · isolation levels",
        "join algorithms · nested loop · hash join · merge join",
        "OLTP · OLAP · columnar · warehouse · star schema",
        "optimizer hints · statistics · histograms · extended statistics",
    ],
    "sec_checklist_noise.pdf": [
        "SECURITY CHECKLIST — Reference Terms",
        "firewall · proxy · VPN · NAC · segmentation · DMZ",
        "zero trust · microsegmentation · SASE · ZTNA",
        "TLS · certificates · CA · PKI · cipher suites · forward secrecy",
        "IAM · SSO · SAML · OIDC · MFA · passwords · biometrics",
        "endpoint detection · EDR · antivirus · sandboxing",
        "SOC · SIEM · SOAR · threat hunting · MITRE ATT&CK",
        "incident response · playbooks · containment · eradication · lessons learned",
        "ransomware · phishing · social engineering · vishing · BEC",
        "audit · compliance · ISO 27001 · NIST CSF · GDPR · pen testing",
    ],
    "stats_terms_noise.pdf": [
        "STATISTICS TERMS — Trial Reference",
        "randomized controlled trial · double blind · placebo · comparator arm",
        "p-value · significance level · power · sample size · effect size",
        "confidence interval · margin of error · point estimate · CI width",
        "Kaplan-Meier · survival curve · median survival · log-rank test · hazard ratio",
        "interim analysis · alpha spending · group sequential · futility stopping",
        "subgroup analysis · multiplicity · adjustment · Bonferroni",
        "endpoints · primary · secondary · surrogate · composite endpoints",
        "bias · confounding · allocation concealment · intention-to-treat · per-protocol",
        "DSMB · independent review · unblinding · stopping rules",
    ],
}

for name, paras in {**DEEP, **NOISE}.items():
    write_pdf(os.path.join(CORPUS, name), paras)

QUERIES = [
    {"id": 1, "query": "How should I size a photovoltaic array for a rooftop installation?",
     "target": "solar_pv_systems.pdf"},
    {"id": 2, "query": "Lead-acid vs lithium-ion batteries for off-grid storage — which wins?",
     "target": "solar_storage.pdf"},
    {"id": 3, "query": "How does Greek legislation promote net metering for households?",
     "target": "el_ananeosi_energeia.pdf"},
    {"id": 4, "query": "Explain the trade-offs between full-text search indexes and vector embeddings",
     "target": "db_fts_vs_knn.pdf"},
    {"id": 5, "query": "How does a B-tree balance, and what fan-out does it use?",
     "target": "db_b_tree_notes.pdf"},
    {"id": 6, "query": "Πώς επηρεάζει η ποσότητα δεδομένων την επίδοση ενός ευρετηρίου;",
     "target": "el_katatasi_vasis_dedomenon.pdf"},
    {"id": 7, "query": "What are the core principles of a zero trust security architecture?",
     "target": "sec_zero_trust.pdf"},
    {"id": 8, "query": "Walk me through the steps of a TLS 1.3 handshake",
     "target": "sec_tls_handshake.pdf"},
    {"id": 9, "query": "How do adaptive trial designs change sample size mid-study?",
     "target": "stats_adaptive_trials.pdf"},
    {"id": 10, "query": "Θέλω να καταλάβω τι είναι ο έλεγχος log-rank στην επιβίωση.",
     "target": "stats_survival_km.pdf"},
]

with open(os.path.join(CORPUS, "queries.json"), "w", encoding="utf-8") as f:
    json.dump(QUERIES, f, ensure_ascii=False, indent=2)
print("wrote queries.json (%d queries)" % len(QUERIES))
print("done:", CORPUS)

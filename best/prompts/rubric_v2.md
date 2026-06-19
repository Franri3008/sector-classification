# Gold-labeling rubric v2 — sharpened edge cases

Same task as v1: assign each topic the single best NVIDIA industry (NV01–NV15) or
`NONE`. v2 resolves the ambiguous cases that two independent annotators disagreed on,
using **NVIDIA's own taxonomy definitions** as the tie-breaker (decided on principle,
not to match any classifier). Label from scratch and reason independently.

## The 15 industries (unchanged from v1)
NV01 Architecture/Engineering/Construction · NV02 Automotive · NV03 Energy ·
NV04 Financial Services · NV05 Government · NV06 Healthcare & Life Sciences ·
NV07 Higher Education & Research · NV08 Industrial · NV09 Manufacturing ·
NV10 Media & Entertainment · NV11 Restaurants/Quick-Service · NV12 Retail & CPG ·
NV13 Robotics · NV14 Semiconductor · NV15 Telecommunications.

## Sharpened rules (apply these consistently)

1. **NV06 Healthcare & Life Sciences is broad.** Clinical medicine, biomedical and
   life-science research, pharmacology, genomics, diagnostics, medical devices,
   **mental-health care, dentistry/oral health, and veterinary medicine** all belong
   to NV06 — they are health & life sciences. (v1 wrongly excluded dentistry/vet/mental
   health.) EXCLUDE: basic chemistry/physics/biology with no health framing; nutrition
   as food science (NONE) unless it is clinical; plant/agriculture science.

2. **NV03 Energy includes energy storage.** Grid, generation, transmission/distribution,
   **oil & gas incl. drilling/boreholes/wells**, renewables, and **energy-storage
   materials and devices (batteries, supercapacitors) for grid/EV/vehicle scale** are
   NV03. EXCLUDE consumer-appliance energy efficiency (a fridge/HVAC unit → NONE).

3. **NV09 Manufacturing = factory PROCESSES, not finished products.** Production and
   fabrication processes and factory tooling/operations — machining, CNC, cutting
   tools, metalworking, casting/molding, welding, additive manufacturing, assembly,
   defect/quality inspection, PLM — are NV09. A patent for a finished CONSUMER product's
   structure (refrigerator, lock, woven fabric pattern, furniture) → that product's
   field → usually NONE. (NV08 Industrial = process-plant operations: refineries,
   pipelines, SCADA, predictive maintenance.)

4. **NV15 Telecom includes "mobile".** Wireless/RAN/5G-6G, networks, telecom
   infrastructure, fiber, spectrum, and "mobile" as a connectivity category → NV15.
   Generic network security / authentication / encryption → NONE (general-purpose).

5. **NV10 Media includes social/online media.** Film/broadcast/streaming/animation/VFX/
   content/advertising AND social-media or online-content platforms → NV10.

6. **NV05 Government = running the public sector.** Public administration, agencies,
   defense, national security, regulatory compliance, census, public services
   (incl. corrections/prisons, emergency services). The academic STUDY of law, politics,
   history, foreign policy, or public policy → NONE (that is social science/humanities).

7. **NV07 = the education/research enterprise itself.** Universities, scholarship,
   research funding/management, scholarly publishing, and research ABOUT education/
   teaching/academia → NV07. A research topic that merely USES academic methods on
   another subject belongs to that subject's industry, not NV07.

8. **General-purpose technology → NONE.** Plain machine learning / AI methods, IoT,
   blockchain / crypto / smart contracts, cybersecurity, generic computer vision /
   image processing / biometrics, signal processing, optimization, generic data
   management → NONE, UNLESS the topic is specifically about one vertical's product or
   operations (e.g. "vehicle LiDAR perception" → NV02).

9. **NONE fields (unchanged).** Pure social science, humanities, law, arts, linguistics,
   history, pure mathematics, geology/earth science, ecology, primary agriculture/
   forestry, sports, tourism, apparel/textiles/fashion, cosmetics/personal-care,
   generic chemistry/physics/materials not tied to a vertical, generic consumer
   goods/food; anything fitting only Gaming, Supercomputing, or Smart Cities (dropped).

## Output
JSON array, one object per topic in input order, to the path you are given:
`{"id": "<exact id>", "label": "NVxx|NONE", "confidence": 0-1, "reason": "<=12 words"}`.
All rows exactly once. Output only the file.

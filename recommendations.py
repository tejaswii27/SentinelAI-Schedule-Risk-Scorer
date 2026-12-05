"""
Shared standard-practices recommendation library.
Used by both app.py (incident dashboard) and schedule_app.py (schedule risk scorer).
Rule-based and fixed on purpose — recommendations must be standard safe
practices only, never freely generated, per the project's guardrails.
"""

RECOMMENDATIONS = {
    "Trench Excavation": [
        "Shore or slope all excavations over 1.5m per standard trenching guidelines",
        "Keep spoil piles at least 0.6m back from trench edge",
        "Inspect trench daily and after any rain event before re-entry",
        "Ensure a ladder or ramp is within 8m of workers at all times",
    ],
    "Scaffolding Assembly": [
        "Verify scaffold tag is current before each shift",
        "Confirm guardrails, mid-rails, and toe boards on every working level",
        "Inspect base plates/outriggers on sloped or soft ground before use",
        "Require harness tie-off above 1.8m per fall-protection policy",
    ],
    "Steel Beam Welding": [
        "Assign a dedicated fire watch for all hot work",
        "Clear combustible materials at least 10m from the welding zone",
        "Verify hot work permit is current before starting",
        "Use spark shields/curtains when working near enclosed or occupied areas",
    ],
    "Tower Crane Operations": [
        "Maintain exclusion zone under all active lifts",
        "Use taglines on long or awkward loads",
        "Halt lifts above rated wind speed without supervisor sign-off",
        "Confirm radio communication with banksman before every lift",
    ],
    "Electrical Wiring": [
        "Apply lockout-tagout (LOTO) with full worker ID and date before work begins",
        "Test circuits with a meter even after LOTO is applied",
        "Keep electrical work areas free of standing water",
        "Use GFCI protection on all temporary power runs",
    ],
    "Concrete Pouring": [
        "Inspect formwork and pump lines before each pour",
        "Barricade the pour zone and enforce a clear splash radius",
        "Station a spotter during pump-line clearing operations",
        "Pause pours immediately if formwork shows signs of bulging",
    ],
    "Roof Waterproofing": [
        "Maintain anchor point and harness use near all unprotected edges",
        "Never leave open-flame torches unattended near membrane rolls",
        "Check surface conditions for slip risk before starting work",
        "Keep a clear, marked egress path during torch-applied work",
    ],
    "Facade Cladding": [
        "Inspect suspended platform cables before each shift",
        "Require secondary tie-off during all panel fixing operations",
        "Use certified rigging and taglines for all panel lifts",
        "Suspend work during high-wind conditions per site policy",
    ],
    "HVAC Duct Fitting": [
        "Use stable, rated platforms instead of ladders for overhead duct work",
        "Install edge guards on exposed sheet metal near walkways",
        "Barricade areas beneath suspended duct sections during installation",
        "Use a two-person lift/rigging team for duct sections over 15kg",
    ],
    "Plumbing Rough-In": [
        "Use a gas monitor before entering confined crawlspaces",
        "Ensure ventilation is active before starting solvent-based work",
        "Keep walkways clear of uncoiled pipe and tools",
        "Provide biohazard PPE when work involves exposure to wastewater",
    ],
    "Material Staging": [
        "Enforce a spotter requirement for all forklift movement near pedestrians",
        "Keep material stacks within rated height guidelines",
        "Maintain clear, marked emergency egress routes at all times",
        "Strap and stabilize all staged materials near active walkways",
    ],
    "Interior Painting": [
        "Run ventilation fans before starting solvent-based painting",
        "Level and secure ladders before use, especially near openings",
        "Barricade stairwell openings when working nearby",
        "Use respirators in enclosed rooms with limited air exchange",
    ],
}

DEFAULT_RECOMMENDATIONS = [
    "Conduct a pre-task hazard briefing before work begins",
    "Confirm required PPE is worn and in good condition",
    "Verify permits and inspections are current for this activity",
    "Keep work area barricaded from uninvolved personnel",
]


def get_recommendations(activity: str, n: int = 4) -> list:
    """Return up to n standard-practice recommendations for an activity."""
    return RECOMMENDATIONS.get(activity, DEFAULT_RECOMMENDATIONS)[:n]

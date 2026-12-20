from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Flowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "EdgeVision_AI_Project_Documentation.pdf"

NAVY = HexColor("#0D1B2A")
BLUE = HexColor("#1F4E78")
SKY = HexColor("#9CCBFF")
TEAL = HexColor("#1B998B")
ORANGE = HexColor("#F4A261")
PALE = HexColor("#EEF5FC")
GRAY = HexColor("#5B6770")


class FlowDiagram(Flowable):
    def __init__(self, width=7.0 * inch, height=2.2 * inch):
        super().__init__()
        self.width, self.height = width, height

    def draw(self):
        c = self.canv
        labels = [
            ("Camera inputs", "Phone / IP / CCTV / video"),
            ("Edge AI", "YOLO11 + ByteTrack"),
            ("Decision layer", "Rules, zones, alerts"),
            ("Evidence", "Clips, SQLite, PDF, ZIP"),
        ]
        box_w, box_h = 1.52 * inch, 0.82 * inch
        gap = 0.25 * inch
        x, y = 0, 0.8 * inch
        for index, (title, detail) in enumerate(labels):
            c.setFillColor(PALE if index % 2 == 0 else HexColor("#E9F7F5"))
            c.setStrokeColor(BLUE)
            c.roundRect(x, y, box_w, box_h, 8, fill=1, stroke=1)
            c.setFillColor(NAVY)
            c.setFont("Helvetica-Bold", 10)
            c.drawCentredString(x + box_w / 2, y + 0.49 * inch, title)
            c.setFont("Helvetica", 7.5)
            c.drawCentredString(x + box_w / 2, y + 0.26 * inch, detail)
            if index < len(labels) - 1:
                arrow_x = x + box_w + 0.04 * inch
                c.setStrokeColor(TEAL)
                c.setLineWidth(2)
                c.line(arrow_x, y + box_h / 2, x + box_w + gap - 0.06 * inch, y + box_h / 2)
                c.line(x + box_w + gap - 0.12 * inch, y + box_h / 2 + 0.06 * inch, x + box_w + gap - 0.06 * inch, y + box_h / 2)
                c.line(x + box_w + gap - 0.12 * inch, y + box_h / 2 - 0.06 * inch, x + box_w + gap - 0.06 * inch, y + box_h / 2)
            x += box_w + gap
        c.setFillColor(GRAY)
        c.setFont("Helvetica-Oblique", 8)
        c.drawString(0, 0.32 * inch, "Local edge processing keeps live video, detection and evidence on the local device.")


class CameraLayout(Flowable):
    def __init__(self, width=7.0 * inch, height=4.35 * inch):
        super().__init__()
        self.width, self.height = width, height

    def box(self, c, x, y, w, h, label, camera, fill):
        c.setFillColor(fill)
        c.setStrokeColor(BLUE)
        c.roundRect(x, y, w, h, 7, fill=1, stroke=1)
        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 9)
        c.drawCentredString(x + w / 2, y + h - 0.23 * inch, label)
        c.setFillColor(TEAL)
        c.circle(x + w / 2, y + h / 2 - 0.02 * inch, 0.11 * inch, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 7)
        c.drawCentredString(x + w / 2, y + h / 2 - 0.045 * inch, camera)

    def draw(self):
        c = self.canv
        c.setFillColor(HexColor("#F8FAFC"))
        c.setStrokeColor(HexColor("#CAD5E1"))
        c.roundRect(0, 0, self.width, self.height, 10, fill=1, stroke=1)
        self.box(c, 0.25*inch, 2.9*inch, 1.25*inch, 0.9*inch, "Main entrance", "C1", PALE)
        self.box(c, 1.75*inch, 2.9*inch, 1.35*inch, 0.9*inch, "Reception", "C2", PALE)
        self.box(c, 3.35*inch, 2.9*inch, 1.5*inch, 0.9*inch, "Office work area", "C3", HexColor("#E9F7F5"))
        self.box(c, 5.1*inch, 2.9*inch, 1.5*inch, 0.9*inch, "Meeting room", "C7", HexColor("#E9F7F5"))
        self.box(c, 1.0*inch, 1.45*inch, 1.5*inch, 0.9*inch, "Corridor", "C4", PALE)
        self.box(c, 2.8*inch, 1.45*inch, 1.55*inch, 0.9*inch, "Server / store", "C6", HexColor("#FFF0E6"))
        self.box(c, 4.65*inch, 1.45*inch, 1.5*inch, 0.9*inch, "Emergency exit", "C8", HexColor("#FFF0E6"))
        self.box(c, 2.7*inch, 0.25*inch, 1.75*inch, 0.85*inch, "Parking / gate", "C5", HexColor("#FFF7E6"))
        c.setFillColor(GRAY)
        c.setFont("Helvetica", 8)
        c.drawString(0.25*inch, 0.12*inch, "C1-C8 are suggested logical slots; start with 2-3 cameras and scale after testing.")


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=NAVY, alignment=TA_CENTER, spaceAfter=12),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontSize=12, leading=17, textColor=GRAY, alignment=TA_CENTER),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=NAVY, spaceBefore=4, spaceAfter=10),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=BLUE, spaceBefore=8, spaceAfter=5),
        "body": ParagraphStyle("body", parent=base["BodyText"], fontSize=9.5, leading=14, textColor=HexColor("#27323A"), spaceAfter=6),
        "small": ParagraphStyle("small", parent=base["BodyText"], fontSize=8, leading=11, textColor=GRAY),
        "callout": ParagraphStyle("callout", parent=base["BodyText"], fontSize=10, leading=14, textColor=NAVY, backColor=PALE, borderColor=SKY, borderWidth=0.6, borderPadding=8, spaceBefore=6, spaceAfter=10),
    }


def p(text, style):
    return Paragraph(text, style)


def bullet_items(items, s):
    return [p("- " + item, s["body"]) for item in items]


def styled_table(rows, widths=None, header=True):
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.35, HexColor("#B9C8D6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), BLUE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    for row in range(1 if header else 0, len(rows)):
        if row % 2 == 0:
            commands.append(("BACKGROUND", (0, row), (-1, row), HexColor("#F7FAFC")))
    table.setStyle(TableStyle(commands))
    return table


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(HexColor("#CAD5E1"))
    canvas.line(doc.leftMargin, 0.55 * inch, A4[0] - doc.rightMargin, 0.55 * inch)
    canvas.setFillColor(GRAY)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(doc.leftMargin, 0.36 * inch, "EdgeVision AI - Project Documentation")
    canvas.drawRightString(A4[0] - doc.rightMargin, 0.36 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    s = styles()
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=0.62*inch, rightMargin=0.62*inch, topMargin=0.62*inch, bottomMargin=0.75*inch)
    story = []

    story += [Spacer(1, 1.0*inch), p("EdgeVision AI", s["title"]), p("Intelligent CCTV Monitoring, Tracking and Evidence Management System", s["subtitle"]), Spacer(1, 0.35*inch)]
    story += [p("Project Documentation and Interview Guide", ParagraphStyle("cover", parent=s["h2"], alignment=TA_CENTER, textColor=TEAL)), Spacer(1, 0.38*inch)]
    story += [p("EdgeVision AI transforms camera or uploaded-video input into real-time detections, tracking IDs, alerts and integrity-protected evidence. It is designed as a local Edge AI system: the main video processing, SQLite history and evidence generation remain on the local machine.", s["callout"])]
    story += [Spacer(1, 1.1*inch), p("Prepared for project demonstration, interview presentation and technical review.", s["subtitle"]), PageBreak()]

    story += [p("1. Project Overview", s["h1"]), p("The project addresses a common CCTV problem: raw camera footage is difficult to watch continuously and difficult to search later. EdgeVision AI adds automated object detection, tracking, configurable alerting, recording, reporting and evidence validation to provide a practical monitoring dashboard.", s["body"])]
    story += [p("Core objectives", s["h2"])] + bullet_items([
        "Detect people, vehicles and selected objects in live camera feeds or uploaded video.",
        "Track detected objects with stable IDs across frames.",
        "Recognize only consented, registered faces when image quality is sufficient.",
        "Create alerts, snapshots, evidence clips and searchable history.",
        "Support multi-camera layouts, camera health checks and local recording.",
        "Protect evidence using SHA-256 verification and case-bundle export.",
    ], s)
    story += [p("Edge AI architecture", s["h2"]), FlowDiagram(), p("The dashboard separates camera reading, AI inference, recording and notifications so slow network streams or email tasks do not unnecessarily block the live interface.", s["small"]), PageBreak()]

    story += [p("2. System Features", s["h1"])]
    feature_rows = [["Feature", "What it does", "Value"]]
    for row in [
        ("Object detection", "YOLO11 detects person, car, motorcycle, bus and truck.", "Turns video into searchable events."),
        ("Object tracking", "ByteTrack maintains a track ID for an object across frames.", "Shows movement and avoids duplicate counting."),
        ("Vehicle monitoring", "Vehicle classes, parking or gate presets and tracking overlays.", "Useful for gates, parking and traffic areas."),
        ("Known-face recognition", "Matches consented registered faces after quality checks and repeated confirmation.", "Entrance verification and optional attendance support."),
        ("Face quality controls", "Checks size, blur and lighting before a match is trusted.", "Reduces false identity claims."),
        ("Emotion and 3D face tools", "Optional local modules for face analysis and head-pose/mesh experiments.", "Demonstration and research features; not required for core CCTV."),
        ("Smart zones", "Marks camera areas as occupied, empty or away.", "Supports office work-zone monitoring."),
        ("Auto digital zoom", "Creates a crop around a person, vehicle or largest object.", "Helps an operator inspect activity."),
        ("Phone-use clue", "Detects a phone near a tracked person for review.", "A review clue only; it cannot prove phone usage."),
    ]:
        feature_rows.append([p(row[0], s["small"]), p(row[1], s["small"]), p(row[2], s["small"])])
    story += [styled_table(feature_rows, [1.35*inch, 3.1*inch, 1.85*inch]), PageBreak()]

    story += [p("3. Camera Monitoring and Layout", s["h1"]), p("Each saved camera can have a location, purpose, monitoring preset, zone configuration, recording settings and optional coordinates. Start with a small number of cameras, validate performance, then scale gradually.", s["body"]), p("Recommended office layout", s["h2"]), CameraLayout(), Spacer(1, 0.08*inch)]
    layout_rows = [["Camera", "Area", "Recommended monitoring"]]
    for row in [
        ("C1", "Main entrance", "Known-face entry, visitor alert, attendance, person counter"),
        ("C2", "Reception", "Visitor presence and waiting-area monitoring"),
        ("C3", "Office work area", "Smart zones, occupancy and optional phone-use clue"),
        ("C4", "Corridor", "Movement, restricted-door activity and people count"),
        ("C5", "Parking / gate", "Person and vehicle detection, gate counter"),
        ("C6", "Server / store room", "High-severity restricted-entry alert and recording"),
        ("C7", "Meeting room", "Room occupancy"),
        ("C8", "Emergency exit", "Exit-door access alert"),
    ]:
        layout_rows.append([p(row[0], s["small"]), p(row[1], s["small"]), p(row[2], s["small"])])
    story += [styled_table(layout_rows, [0.55*inch, 1.65*inch, 4.1*inch]), PageBreak()]

    story += [p("4. Alerts, Incidents and Evidence", s["h1"])]
    story += [p("Alert workflow", s["h2"])] + bullet_items([
        "A configured detection, unknown face, smart-zone event or camera-tamper condition creates an alert.",
        "Severity is labeled Low, Medium or High. Smart rules can apply a camera, trigger and time schedule.",
        "Cooldown controls prevent repeated snapshots, clips, sounds and emails for the same event.",
        "Manual Incident lets an operator create a clip when they observe an important event.",
        "Alert clips preserve approximately 15 seconds before and 30 seconds after an incident.",
        "The event log supports Seen, Investigating and Resolved status updates.",
    ], s)
    story += [p("Evidence management", s["h2"])] + bullet_items([
        "Continuous recordings are indexed in SQLite and split into manageable files.",
        "Alert history search filters by time, camera, alert, face label and location.",
        "Incident PDF reports include event metadata, operator notes and a related recording reference when available.",
        "Case ZIP export packages the report, metadata, notes, hash manifest and suitable-size related evidence.",
        "SHA-256 is calculated after a recording closes. Verify Hash recalculates the value to identify alteration or corruption.",
    ], s)
    story += [p("Important evidence statement: a hash verifies file consistency. It does not by itself prove the real-world event or identity; an operator must review the footage.", s["callout"]), PageBreak()]

    story += [p("5. Camera Health, Safety and Operations", s["h1"])]
    health_rows = [["Operational feature", "Purpose"]]
    for row in [
        ("Camera health", "Shows connection state, stream FPS, brightness, reconnect count, recording state and current file."),
        ("Tamper safety", "Flags a very dark/covered lens or an exactly frozen stream; quiet scenes are not treated as tampering."),
        ("Offline recovery", "Reader retries network camera connections and can email offline/back-online status."),
        ("Recording protection", "Pauses recording if available disk space is below the configured safety limit."),
        ("Storage retention", "Uses local folders and retention cleanup for old footage."),
        ("Live map", "Shows camera locations when GPS coordinates are configured."),
        ("Role-based access", "Supports local Admin, Security and Viewer roles when login is enabled."),
    ]:
        health_rows.append([p(row[0], s["small"]), p(row[1], s["small"])])
    story += [styled_table(health_rows, [2.0*inch, 4.3*inch]), Spacer(1, 0.18*inch)]
    story += [p("Cross-camera appearance continuity", s["h2"]), p("The project can show possible continuity clues using visible clothing/body colour patterns across selected cameras. This is not facial recognition and must not be treated as an identity decision. It is an optional operator-review clue only.", s["body"]), PageBreak()]

    story += [p("6. Technology Stack and Performance", s["h1"])]
    stack_rows = [["Component", "Technology", "Role"]]
    for row in [
        ("Application", "Python + Streamlit", "Interactive dashboard, controls, reports and local user interface"),
        ("Detection", "Ultralytics YOLO11", "Real-time object and vehicle detection"),
        ("Tracking", "ByteTrack / Ultralytics tracker", "Stable per-object tracking IDs"),
        ("Video", "OpenCV + FFmpeg", "Camera reading, image processing, recording and browser-friendly playback"),
        ("AMD acceleration", "ONNX Runtime DirectML", "Local inference acceleration on AMD graphics"),
        ("NVIDIA option", "TensorRT", "Separate NVIDIA GPU optimization path"),
        ("Data", "SQLite + CSV", "Cameras, recordings, alerts, attendance and export history"),
        ("Face tools", "InsightFace / DeepFace / MediaPipe", "Optional local face matching and analysis components"),
        ("Integrity", "SHA-256", "Evidence file fingerprint and verification"),
    ]:
        stack_rows.append([p(row[0], s["small"]), p(row[1], s["small"]), p(row[2], s["small"])])
    story += [styled_table(stack_rows, [1.2*inch, 1.8*inch, 3.3*inch]), Spacer(1, 0.16*inch)]
    story += [p("Benchmark notes", s["h2"]), p("Recorded benchmark results: AMD DirectML achieved about 88.23 inference FPS. NVIDIA TensorRT on a Tesla T4 achieved about 464.42 inference FPS, reported as about 5.02 times the PyTorch speed in the benchmark. Actual live performance depends on camera resolution, model size, network quality, CPU/RAM and how many cameras run concurrently.", s["body"]), PageBreak()]

    story += [p("7. Privacy, Limitations and Responsible Use", s["h1"])]
    story += [p("Privacy safeguards", s["h2"])] + bullet_items([
        "Use face recognition only for informed, consented and registered individuals.",
        "Use clear signage and follow local policy before monitoring people or storing recordings.",
        "Keep face and appearance outputs as operator-review evidence, not automatic decisions.",
        "Use privacy masks for private areas, screens or neighboring property when required.",
        "Keep email credentials and camera URLs in environment variables, not public repositories.",
    ], s)
    story += [p("Known limitations", s["h2"])] + bullet_items([
        "Poor light, backlighting, a small face, blur, occlusion and extreme pose reduce face-match reliability.",
        "Network camera streams can freeze or reconnect; health monitoring reports these conditions.",
        "Cloud hosting is suitable for demonstration pages, but heavy live streams and GPU face processing are more reliable on a local Edge AI machine.",
        "Appearance continuity is a weak visual clue and must never be used as identity proof.",
    ], s)
    story += [PageBreak()]

    story += [p("8. Demonstration and Interview Guide", s["h1"])]
    demo_rows = [["Step", "What to show", "Suggested explanation"]]
    for row in [
        ("1", "Project home", "Introduce EdgeVision AI as a local AI CCTV monitoring and evidence platform."),
        ("2", "Camera manager", "Explain camera purpose, location, presets and easy multi-camera administration."),
        ("3", "Live or uploaded video", "Show YOLO11 boxes and ByteTrack IDs. Use recorded test footage when no CCTV camera is available."),
        ("4", "Known-face screen", "Show a consented registered profile and state that clear lighting and multiple confirmation checks are needed."),
        ("5", "Alert / Manual Incident", "Show severity, event log, acknowledgment and evidence clip creation."),
        ("6", "Alert History", "Generate an incident PDF and Case ZIP."),
        ("7", "Recorded Playback", "Show SHA-256 hash and Verify Hash."),
        ("8", "Performance", "Explain local DirectML on AMD and separate TensorRT path for NVIDIA hardware."),
    ]:
        demo_rows.append([p(row[0], s["small"]), p(row[1], s["small"]), p(row[2], s["small"])])
    story += [styled_table(demo_rows, [0.45*inch, 1.7*inch, 4.15*inch]), Spacer(1, 0.2*inch)]
    story += [p("Interview conclusion", s["h2"]), p("EdgeVision AI converts passive CCTV footage into a practical workflow: detect, track, alert, record, search, report and verify. It is designed to keep the human operator in control while using local Edge AI to reduce delay and improve data privacy.", s["callout"])]

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    build()

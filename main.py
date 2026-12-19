
import tkinter as tk
from tkinter import messagebox
from pathlib import Path
import time
import cv2
import mediapipe as mp
from PIL import Image, ImageTk, ImageOps


# =========================================================
# APPLICATION CONFIGURATION
# =========================================================

APP_NAME = "VISION TRACK"
APP_SUBTITLE = "MULTI-HAND RECOGNITION SYSTEM"

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"

MAX_HANDS = 8

DETECTION_CONFIDENCE = 0.60
PRESENCE_CONFIDENCE = 0.60
TRACKING_CONFIDENCE = 0.60

# Counter stabilization
INCREASE_DELAY = 0.30
DECREASE_DELAY = 0.65

# Camera settings
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
TARGET_FPS_DELAY = 15


# =========================================================
# COLOUR PALETTE
# =========================================================

BG = "#101722"
SIDEBAR = "#151F2D"
SURFACE = "#1B2838"
SURFACE_LIGHT = "#223246"

TEXT = "#EDF3F8"
MUTED = "#91A2B5"

ACCENT = "#75A9D6"
ACCENT_DARK = "#426D96"

GREEN = "#79C9A5"
RED = "#D98282"
YELLOW = "#E6C47A"

BORDER = "#2B3A4C"


# =========================================================
# MEDIAPIPE INITIALIZATION
# =========================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Hand Landmarker model not found:\n{MODEL_PATH}\n\n"
        "Download hand_landmarker.task and place it "
        "in the project folder."
    )

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=MAX_HANDS,
    min_hand_detection_confidence=DETECTION_CONFIDENCE,
    min_hand_presence_confidence=PRESENCE_CONFIDENCE,
    min_tracking_confidence=TRACKING_CONFIDENCE
)

landmarker = HandLandmarker.create_from_options(options)


# =========================================================
# APPLICATION
# =========================================================

class VisionTrackApp:

    def __init__(self, root):

        self.root = root

        self.root.title(
            f"{APP_NAME} | {APP_SUBTITLE}"
        )

        self.root.geometry("1360x820")
        self.root.minsize(1120, 720)
        self.root.configure(bg=BG)

        # Camera state
        self.camera = None
        self.running = False
        self.paused = False
        self.closing = False

        # Callback control
        self.after_id = None
        self.last_timestamp = 0

        # Detection information
        self.current_count = 0
        self.stable_count = 0

        self.pending_count = None
        self.pending_since = None

        self.total_detections = 0

        # Performance
        self.last_frame_time = None
        self.fps = 0.0
        self.frame_counter = 0

        # Display variables
        self.status_var = tk.StringVar(
            value="SYSTEM READY"
        )

        self.hand_count_var = tk.StringVar(
            value="0"
        )

        self.fps_var = tk.StringVar(
            value="0 FPS"
        )

        self.confidence_var = tk.StringVar(
            value="--"
        )

        self.limit_var = tk.StringVar(
            value=f"0 / {MAX_HANDS}"
        )

        self.landmarks_var = tk.StringVar(
            value="0 POINTS"
        )

        self.left_var = tk.StringVar(value="0")
        self.right_var = tk.StringVar(value="0")

        self._build_interface()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

    # =====================================================
    # UI HELPERS
    # =====================================================

    def make_label(
        self,
        parent,
        text,
        size=10,
        color=TEXT,
        weight="normal",
        bg=None
    ):

        return tk.Label(
            parent,
            text=text,
            font=("Segoe UI", size, weight),
            fg=color,
            bg=bg or parent.cget("bg")
        )

    def make_card(self, parent):

        return tk.Frame(
            parent,
            bg=SURFACE,
            highlightbackground=BORDER,
            highlightthickness=1
        )

    def make_button(
        self,
        parent,
        text,
        command,
        bg=SURFACE_LIGHT,
        fg=TEXT
    ):

        return tk.Button(
            parent,
            text=text,
            command=command,
            font=("Segoe UI", 10, "bold"),
            bg=bg,
            fg=fg,
            activebackground=ACCENT_DARK,
            activeforeground=TEXT,
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=18,
            pady=11
        )

    # =====================================================
    # BUILD INTERFACE
    # =====================================================

    def _build_interface(self):

        # Main layout
        self.main_container = tk.Frame(
            self.root,
            bg=BG
        )

        self.main_container.pack(
            fill="both",
            expand=True
        )

        # Sidebar
        self.sidebar = tk.Frame(
            self.main_container,
            bg=SIDEBAR,
            width=245
        )

        self.sidebar.pack(
            side="left",
            fill="y"
        )

        self.sidebar.pack_propagate(False)

        self._build_sidebar()

        # Main content
        self.content = tk.Frame(
            self.main_container,
            bg=BG
        )

        self.content.pack(
            side="left",
            fill="both",
            expand=True,
            padx=28,
            pady=24
        )

        self._build_header()
        self._build_statistics()
        self._build_workspace()
        self._build_footer()

    # =====================================================
    # SIDEBAR
    # =====================================================

    def _build_sidebar(self):

        logo_area = tk.Frame(
            self.sidebar,
            bg=SIDEBAR
        )

        logo_area.pack(
            fill="x",
            padx=23,
            pady=(32, 38)
        )

        self.make_label(
            logo_area,
            "V / T",
            25,
            ACCENT,
            "bold"
        ).pack(anchor="w")

        self.make_label(
            logo_area,
            APP_NAME,
            15,
            TEXT,
            "bold"
        ).pack(anchor="w", pady=(5, 0))

        self.make_label(
            logo_area,
            "COMPUTER VISION LAB",
            8,
            MUTED,
            "bold"
        ).pack(anchor="w", pady=(4, 0))

        self.make_label(
            self.sidebar,
            "WORKSPACE",
            8,
            MUTED,
            "bold"
        ).pack(anchor="w", padx=24)

        navigation = tk.Frame(
            self.sidebar,
            bg=SIDEBAR
        )

        navigation.pack(
            fill="x",
            padx=12,
            pady=12
        )

        self.make_label(
            navigation,
            "●   Live Detection",
            11,
            TEXT,
            "bold",
            bg=SURFACE_LIGHT
        ).pack(
            fill="x",
            padx=5,
            pady=5,
            ipady=12
        )

        self.make_label(
            self.sidebar,
            "MODEL SETTINGS",
            8,
            MUTED,
            "bold"
        ).pack(
            anchor="w",
            padx=24,
            pady=(25, 12)
        )

        settings = tk.Frame(
            self.sidebar,
            bg=SIDEBAR
        )

        settings.pack(
            fill="x",
            padx=24
        )

        self.make_label(
            settings,
            "Detection capacity",
            9,
            MUTED
        ).pack(anchor="w")

        self.make_label(
            settings,
            f"Up to {MAX_HANDS} hands",
            12,
            TEXT,
            "bold"
        ).pack(
            anchor="w",
            pady=(5, 14)
        )

        self.make_label(
            settings,
            "Tracking engine",
            9,
            MUTED
        ).pack(anchor="w")

        self.make_label(
            settings,
            "MediaPipe Tasks",
            11,
            TEXT,
            "bold"
        ).pack(
            anchor="w",
            pady=(5, 14)
        )

        self.make_label(
            settings,
            "Landmark points",
            9,
            MUTED
        ).pack(anchor="w")

        self.make_label(
            settings,
            "21 per hand",
            11,
            TEXT,
            "bold"
        ).pack(
            anchor="w",
            pady=(5, 0)
        )

        bottom = tk.Frame(
            self.sidebar,
            bg=SIDEBAR
        )

        bottom.pack(
            side="bottom",
            fill="x",
            padx=22,
            pady=25
        )

        tk.Frame(
            bottom,
            bg=BORDER,
            height=1
        ).pack(fill="x", pady=(0, 15))

        self.make_label(
            bottom,
            "VISION TRACK  •  v2.0",
            8,
            MUTED,
            "bold"
        ).pack(anchor="w")

        self.make_label(
            bottom,
            "Multi-hand recognition",
            9,
            MUTED
        ).pack(
            anchor="w",
            pady=(5, 0)
        )

    # =====================================================
    # HEADER
    # =====================================================

    def _build_header(self):

        header = tk.Frame(
            self.content,
            bg=BG
        )

        header.pack(
            fill="x",
            pady=(0, 22)
        )

        left = tk.Frame(
            header,
            bg=BG
        )

        left.pack(side="left")

        self.make_label(
            left,
            "LIVE MONITORING",
            9,
            ACCENT,
            "bold"
        ).pack(anchor="w")

        self.make_label(
            left,
            "Hand Detection Studio",
            23,
            TEXT,
            "bold"
        ).pack(
            anchor="w",
            pady=(5, 3)
        )

        self.make_label(
            left,
            "Real-time multi-hand tracking and landmark visualization",
            10,
            MUTED
        ).pack(anchor="w")

        right = tk.Frame(
            header,
            bg=BG
        )

        right.pack(
            side="right",
            anchor="center"
        )

        self.status_indicator = tk.Label(
            right,
            text="● SYSTEM READY",
            font=("Segoe UI", 9, "bold"),
            fg=GREEN,
            bg=SURFACE,
            padx=15,
            pady=10
        )

        self.status_indicator.pack()

    # =====================================================
    # STATISTICS
    # =====================================================

    def _build_statistics(self):

        stats = tk.Frame(
            self.content,
            bg=BG
        )

        stats.pack(
            fill="x",
            pady=(0, 20)
        )

        self._stat_card(
            stats,
            "DETECTED HANDS",
            self.hand_count_var,
            "Currently visible",
            0
        )

        self._stat_card(
            stats,
            "PROCESSING SPEED",
            self.fps_var,
            "Frames per second",
            1
        )

        self._stat_card(
            stats,
            "HAND CONFIDENCE",
            self.confidence_var,
            "Average classification score",
            2
        )

        self._stat_card(
            stats,
            "DETECTION CAPACITY",
            self.limit_var,
            "Current / maximum",
            3
        )

        for i in range(4):
            stats.grid_columnconfigure(
                i,
                weight=1,
                uniform="stats"
            )

    def _stat_card(
        self,
        parent,
        title,
        variable,
        subtitle,
        column
    ):

        card = self.make_card(parent)

        card.grid(
            row=0,
            column=column,
            sticky="nsew",
            padx=5,
            ipady=12
        )

        self.make_label(
            card,
            title,
            8,
            MUTED,
            "bold"
        ).pack(
            anchor="w",
            padx=15,
            pady=(10, 8)
        )

        self.make_label(
            card,
            variable.get(),
            20,
            TEXT,
            "bold"
        ).pack(
            anchor="w",
            padx=15
        )

        value_label = card.winfo_children()[-1]

        if isinstance(variable, tk.StringVar):
            value_label.configure(
                textvariable=variable
            )

        self.make_label(
            card,
            subtitle,
            8,
            MUTED
        ).pack(
            anchor="w",
            padx=15,
            pady=(5, 5)
        )

    # =====================================================
    # WORKSPACE
    # =====================================================

    def _build_workspace(self):
    
        workspace = tk.Frame(
            self.content,
            bg=BG
        )

        workspace.pack(
            fill="both",
            expand=True
        )

        # Camera section
        camera_panel = self.make_card(workspace)

        camera_panel.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 12)
        )

        camera_header = tk.Frame(
            camera_panel,
            bg=SURFACE
        )

        camera_header.pack(
            fill="x",
            padx=18,
            pady=15
        )

        self.make_label(
            camera_header,
            "CAMERA FEED",
            10,
            TEXT,
            "bold"
        ).pack(side="left")

        self.camera_status = self.make_label(
            camera_header,
            "● OFFLINE",
            8,
            RED,
            "bold"
        )

        self.camera_status.pack(side="right")

        # Preview
        preview_area = tk.Frame(
            camera_panel,
            bg="#0B111A"
        )

        preview_area.pack(
            fill="both",
            expand=True,
            padx=16,
            pady=(0, 15)
        )

        self.preview_label = tk.Label(
            preview_area,
            text="CAMERA PREVIEW\n\n"
                 "Start your camera to begin detection",
            font=("Segoe UI", 12),
            fg=MUTED,
            bg="#0B111A",
            justify="center"
        )

        self.preview_label.pack(
            fill="both",
            expand=True
        )

        # Controls
        controls = tk.Frame(
            camera_panel,
            bg=SURFACE
        )

        controls.pack(
            fill="x",
            padx=16,
            pady=(0, 16)
        )

        self.start_button = self.make_button(
            controls,
            "START CAMERA",
            self.start_camera,
            bg=ACCENT_DARK
        )

        self.start_button.pack(
            side="left",
            padx=(0, 8)
        )

        self.pause_button = self.make_button(
            controls,
            "PAUSE",
            self.pause_camera
        )

        self.pause_button.pack(
            side="left",
            padx=8
        )

        self.pause_button.configure(
            state="disabled"
        )

        self.stop_button = self.make_button(
            controls,
            "STOP",
            self.stop_camera,
            bg=SURFACE_LIGHT
        )

        self.stop_button.pack(
            side="left",
            padx=8
        )

        self.stop_button.configure(
            state="disabled"
        )

        # Right analytics panel
        analytics = self.make_card(workspace)

        analytics.pack(
            side="right",
            fill="y",
            padx=(0, 0)
        )

        analytics.configure(width=235)
        analytics.pack_propagate(False)

        self.make_label(
            analytics,
            "DETECTION INSIGHTS",
            10,
            TEXT,
            "bold"
        ).pack(
            anchor="w",
            padx=17,
            pady=(20, 20)
        )

        self._insight(
            analytics,
            "LANDMARKS",
            self.landmarks_var
        )

        self._insight(
            analytics,
            "LEFT HANDS",
            self.left_var
        )

        self._insight(
            analytics,
            "RIGHT HANDS",
            self.right_var
        )

        tk.Frame(
            analytics,
            bg=BORDER,
            height=1
        ).pack(
            fill="x",
            padx=16,
            pady=18
        )

        self.make_label(
            analytics,
            "MODEL INFORMATION",
            8,
            MUTED,
            "bold"
        ).pack(
            anchor="w",
            padx=17,
            pady=(0, 12)
        )

        self.make_label(
            analytics,
            "Model",
            9,
            MUTED
        ).pack(
            anchor="w",
            padx=17
        )

        self.make_label(
            analytics,
            "Hand Landmarker",
            10,
            TEXT,
            "bold"
        ).pack(
            anchor="w",
            padx=17,
            pady=(4, 12)
        )

        self.make_label(
            analytics,
            "Maximum hands",
            9,
            MUTED
        ).pack(
            anchor="w",
            padx=17
        )

        self.make_label(
            analytics,
            str(MAX_HANDS),
            10,
            TEXT,
            "bold"
        ).pack(
            anchor="w",
            padx=17,
            pady=(4, 12)
        )

        self.make_label(
            analytics,
            "Landmarks / hand",
            9,
            MUTED
        ).pack(
            anchor="w",
            padx=17
        )

        self.make_label(
            analytics,
            "21",
            10,
            TEXT,
            "bold"
        ).pack(
            anchor="w",
            padx=17,
            pady=(4, 12)
        )

    def _insight(self, parent, title, variable):

        block = tk.Frame(
            parent,
            bg=SURFACE_LIGHT
        )

        block.pack(
            fill="x",
            padx=15,
            pady=5
        )

        self.make_label(
            block,
            title,
            8,
            MUTED,
            "bold"
        ).pack(
            anchor="w",
            padx=12,
            pady=(10, 3)
        )

        value_label = tk.Label(
            block,
            textvariable=variable,
            font=("Segoe UI", 17, "bold"),
            fg=TEXT,
            bg=SURFACE_LIGHT
        )

        value_label.pack(
            anchor="w",
            padx=12,
            pady=(0, 10)
        )
    


       

    # =====================================================
    # FOOTER
    # =====================================================

    def _build_footer(self):

        footer = tk.Frame(
            self.content,
            bg=BG
        )

        footer.pack(
            fill="x",
            pady=(14, 0)
        )

        self.make_label(
            footer,
            "VISION TRACK  /  REAL-TIME COMPUTER VISION",
            8,
            MUTED,
            "bold"
        ).pack(side="left")

        self.make_label(
            footer,
            "STATUS: READY",
            8,
            GREEN,
            "bold"
        ).pack(side="right")

    # =====================================================
    # CAMERA START
    # =====================================================

    def start_camera(self):

        if self.running:
            return

        try:

            camera = cv2.VideoCapture(
                CAMERA_INDEX,
                cv2.CAP_DSHOW
            )

            if not camera.isOpened():

                camera.release()

                camera = cv2.VideoCapture(
                    CAMERA_INDEX
                )

            if not camera.isOpened():

                raise RuntimeError(
                    "Unable to access webcam. "
                    "Check camera permissions and "
                    "whether another application is using it."
                )

            camera.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                CAMERA_WIDTH
            )

            camera.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                CAMERA_HEIGHT
            )

            camera.set(
                cv2.CAP_PROP_BUFFERSIZE,
                1
            )

            self.camera = camera

            self.running = True
            self.paused = False

            self.last_frame_time = None
            self.last_timestamp = 0

            self.start_button.configure(
                state="disabled"
            )

            self.pause_button.configure(
                state="normal",
                text="PAUSE"
            )

            self.stop_button.configure(
                state="normal"
            )

            self.camera_status.configure(
                text="● CONNECTED",
                fg=GREEN
            )

            self.status_indicator.configure(
                text="● CAMERA ACTIVE",
                fg=GREEN
            )

            self.status_var.set(
                "CAMERA CONNECTED"
            )

            self.schedule_frame()

        except Exception as error:

            messagebox.showerror(
                "Camera Error",
                str(error)
            )

            self.stop_camera()

    # =====================================================
    # FRAME SCHEDULER
    # =====================================================

    def schedule_frame(self):

        if self.closing:
            return

        if self.running and not self.paused:

            self.after_id = self.root.after(
                TARGET_FPS_DELAY,
                self.update_frame
            )

    # =====================================================
    # CAMERA PROCESSING
    # =====================================================

    def update_frame(self):

        self.after_id = None

        if (
            not self.running
            or self.paused
            or self.camera is None
        ):
            return

        success, frame = self.camera.read()

        if not success:

            self.status_var.set(
                "CAMERA FRAME UNAVAILABLE"
            )

            self.schedule_frame()
            return

        # Mirror camera preview
        frame = cv2.flip(frame, 1)

        # Resize for efficient inference
        height, width = frame.shape[:2]

        inference_frame = cv2.resize(
            frame,
            (640, 360),
            interpolation=cv2.INTER_AREA
        )

        rgb_frame = cv2.cvtColor(
            inference_frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # MediaPipe requires increasing timestamps
        timestamp = max(
            int(time.monotonic() * 1000),
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp

        try:

            result = landmarker.detect_for_video(
                mp_image,
                timestamp
            )

        except Exception as error:

            self.status_var.set(
                f"DETECTION ERROR: {error}"
            )

            self.schedule_frame()
            return

        # Detection information
        detected_hands = result.hand_landmarks

        raw_count = len(detected_hands)

        # Classification information
        handedness = result.handedness

        confidence_scores = []

        left_count = 0
        right_count = 0

        total_landmarks = 0

        # Draw all detected hands
        for index, landmarks in enumerate(
            detected_hands
        ):

            label = "Hand"
            confidence = 1.0

            if index < len(handedness):

                categories = handedness[index]

                if categories:

                    category = categories[0]

                    label = category.category_name
                    confidence = category.score

            confidence_scores.append(confidence)

            if label.lower() == "left":
                left_count += 1

            elif label.lower() == "right":
                right_count += 1

            total_landmarks += len(landmarks)

            self.draw_hand(
                inference_frame,
                landmarks,
                index,
                label,
                confidence
            )

        # Stabilized counter
        self.update_stable_counter(raw_count)

        # Performance
        current_time = time.perf_counter()

        if self.last_frame_time is not None:

            elapsed = (
                current_time - self.last_frame_time
            )

            if elapsed > 0:

                instant_fps = 1.0 / elapsed

                if self.fps == 0:
                    self.fps = instant_fps
                else:
                    self.fps = (
                        0.85 * self.fps
                        + 0.15 * instant_fps
                    )

        self.last_frame_time = current_time

        # Update dashboard
        self.update_statistics(
            confidence_scores,
            total_landmarks,
            left_count,
            right_count
        )

        # Render camera
        self.display_frame(inference_frame)

        self.schedule_frame()

    # =====================================================
    # DRAW EACH HAND
    # =====================================================

    def draw_hand(
        self,
        frame,
        landmarks,
        hand_index,
        label,
        confidence
    ):

        height, width = frame.shape[:2]

        points = []

        for landmark in landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))

        # Hand skeleton connections
        connections = (
            mp.tasks.vision.HandLandmarksConnections
            .HAND_CONNECTIONS
        )

        for connection in connections:

            start = connection.start
            end = connection.end

            if (
                start < len(points)
                and end < len(points)
            ):

                cv2.line(
                    frame,
                    points[start],
                    points[end],
                    (180, 185, 125),
                    2,
                    cv2.LINE_AA
                )

        # Landmark points
        for point in points:

            cv2.circle(
                frame,
                point,
                4,
                (215, 175, 100),
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                frame,
                point,
                5,
                (245, 245, 245),
                1,
                cv2.LINE_AA
            )

        # Bounding rectangle
        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]

        x_min = min(x_values)
        x_max = max(x_values)

        y_min = min(y_values)
        y_max = max(y_values)

        padding = 12

        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)

        x_max = min(width - 1, x_max + padding)
        y_max = min(height - 1, y_max + padding)

        cv2.rectangle(
            frame,
            (x_min, y_min),
            (x_max, y_max),
            (180, 185, 125),
            2
        )

        # Hand label
        label_text = (
            f"Hand {hand_index + 1} | "
            f"{label} | {confidence * 100:.0f}%"
        )

        label_y = max(22, y_min - 10)

        cv2.putText(
            frame,
            label_text,
            (x_min, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 240, 245),
            1,
            cv2.LINE_AA
        )

    # =====================================================
    # STABLE COUNTER
    # =====================================================

    def update_stable_counter(self, new_count):

        new_count = min(
            max(new_count, 0),
            MAX_HANDS
        )

        self.current_count = new_count

        if new_count == self.stable_count:

            self.pending_count = None
            self.pending_since = None

            return

        if self.pending_count != new_count:

            self.pending_count = new_count
            self.pending_since = time.monotonic()

            return

        elapsed = (
            time.monotonic() - self.pending_since
        )

        if new_count > self.stable_count:

            required_delay = INCREASE_DELAY

        else:

            required_delay = DECREASE_DELAY

        if elapsed >= required_delay:

            self.stable_count = new_count

            self.pending_count = None
            self.pending_since = None

            self.hand_count_var.set(
                str(self.stable_count)
            )

            self.limit_var.set(
                f"{self.stable_count} / {MAX_HANDS}"
            )

    # =====================================================
    # UPDATE STATISTICS
    # =====================================================

    def update_statistics(
        self,
        confidence_scores,
        total_landmarks,
        left_count,
        right_count
    ):

        self.fps_var.set(
            f"{self.fps:.1f} FPS"
        )

        if confidence_scores:

            average_confidence = (
                sum(confidence_scores)
                / len(confidence_scores)
            )

            self.confidence_var.set(
                f"{average_confidence * 100:.1f}%"
            )

        else:

            self.confidence_var.set("--")

        self.landmarks_var.set(
            f"{total_landmarks} POINTS"
        )

        self.left_var.set(
            str(left_count)
        )

        self.right_var.set(
            str(right_count)
        )

    # =====================================================
    # DISPLAY FRAME
    # =====================================================

    def display_frame(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)

        preview_width = max(
            400,
            self.preview_label.winfo_width()
        )

        preview_height = max(
            250,
            self.preview_label.winfo_height()
        )

        image = ImageOps.contain(
            image,
            (
                preview_width,
                preview_height
            )
        )

        photo = ImageTk.PhotoImage(image)

        self.preview_label.configure(
            image=photo,
            text=""
        )

        self.preview_label.image = photo

    # =====================================================
    # PAUSE CAMERA
    # =====================================================

    def pause_camera(self):

        if not self.running:
            return

        self.paused = not self.paused

        if self.paused:

            if self.after_id is not None:

                self.root.after_cancel(
                    self.after_id
                )

                self.after_id = None

            self.pause_button.configure(
                text="RESUME"
            )

            self.status_indicator.configure(
                text="● PAUSED",
                fg=YELLOW
            )

            self.camera_status.configure(
                text="● PAUSED",
                fg=YELLOW
            )

        else:

            self.pause_button.configure(
                text="PAUSE"
            )

            self.status_indicator.configure(
                text="● CAMERA ACTIVE",
                fg=GREEN
            )

            self.camera_status.configure(
                text="● CONNECTED",
                fg=GREEN
            )

            self.last_frame_time = None

            self.schedule_frame()

    # =====================================================
    # STOP CAMERA
    # =====================================================

    def stop_camera(self):

        self.running = False
        self.paused = False

        if self.after_id is not None:

            try:

                self.root.after_cancel(
                    self.after_id
                )

            except tk.TclError:
                pass

            self.after_id = None

        if self.camera is not None:

            self.camera.release()
            self.camera = None

        self.start_button.configure(
            state="normal"
        )

        self.pause_button.configure(
            state="disabled",
            text="PAUSE"
        )

        self.stop_button.configure(
            state="disabled"
        )

        self.camera_status.configure(
            text="● OFFLINE",
            fg=RED
        )

        self.status_indicator.configure(
            text="● SYSTEM READY",
            fg=GREEN
        )

        self.status_var.set(
            "CAMERA STOPPED"
        )

        self.preview_label.configure(
            image="",
            text="CAMERA PREVIEW\n\n"
                 "Start your camera to begin detection"
        )

        self.preview_label.image = None

        self.stable_count = 0
        self.current_count = 0

        self.pending_count = None
        self.pending_since = None

        self.hand_count_var.set("0")
        self.limit_var.set(f"0 / {MAX_HANDS}")

        self.fps_var.set("0 FPS")
        self.confidence_var.set("--")

        self.landmarks_var.set("0 POINTS")
        self.left_var.set("0")
        self.right_var.set("0")

        self.fps = 0.0
        self.last_frame_time = None

    # =====================================================
    # CLOSE APPLICATION
    # =====================================================

    def close(self):

        if self.closing:
            return

        self.closing = True

        self.stop_camera()

        try:
            landmarker.close()

        except Exception:
            pass

        self.root.destroy()


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = VisionTrackApp(root)

    root.mainloop()

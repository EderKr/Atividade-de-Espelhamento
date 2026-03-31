import base64
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from flask import Flask, render_template
from flask_socketio import SocketIO, emit


app = Flask(__name__)
app.config["SECRET_KEY"] = "arvrcv-secret"
socketio = SocketIO(app, cors_allowed_origins="*")

# Estado global da cena VR
scene_state = {
    "objects": {}
}

# Classificador de rosto
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Cores para diferenciar pessoas no mundo virtual
PERSON_COLORS = [
    "#4CC3D9",
    "#EF2D5E",
    "#7BC8A4",
    "#FFC65D",
    "#B388EB",
    "#FF8A65"
]


@app.route("/")
def index():
    return """
    <h2>Projeto AR/VR + Visão Computacional</h2>
    <p><a href="/cv3d">Abrir câmera / visão computacional</a></p>
    <p><a href="/arvr">Abrir ambiente virtual</a></p>
    """


@app.route("/cv3d")
def cv3d():
    return render_template("cv3d.html")


@app.route("/arvr")
def arvr():
    return render_template("arvr.html")


def decode_base64_image(data_url):
    """
    Converte imagem base64 (data URL) em frame OpenCV (BGR).
    """
    if "," not in data_url:
        return None

    _, encoded = data_url.split(",", 1)
    image_data = base64.b64decode(encoded)
    image = Image.open(BytesIO(image_data)).convert("RGB")
    frame = np.array(image)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return frame


def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


def lerp(current, target, alpha=0.35):
    """
    Interpolação linear para suavizar movimento.
    Quanto menor o alpha, mais suave.
    """
    return current + (target - current) * alpha


def map_face_to_vr(face, frame_width, frame_height):
    """
    Converte coordenadas 2D do rosto na câmera para uma posição 3D aproximada.
    face = (x, y, w, h)
    """
    x, y, w, h = face

    cx = x + w / 2
    cy = y + h / 2

    # Normaliza de 0..1
    nx = cx / frame_width
    ny = cy / frame_height

    # Converte para -1..1
    x_norm = (nx * 2) - 1
    y_norm = 1 - (ny * 2)

    # Mapeamento aproximado no mundo VR
    vr_x = x_norm * 4.0
    vr_y = 1.6 + (y_norm * 1.8)

    # Aproxima profundidade com base no tamanho do rosto
    # rosto maior = mais perto = z menos negativo
    z_from_size = -8 + (160 - w) / 18.0
    vr_z = clamp(z_from_size, -10, -2)

    # Escala do avatar
    scale = clamp(w / 120.0, 0.6, 1.8)

    return {
        "cx": cx,
        "cy": cy,
        "w": w,
        "h": h,
        "vr_x": vr_x,
        "vr_y": vr_y,
        "vr_z": vr_z,
        "scale": scale
    }


def get_person_color(index):
    return PERSON_COLORS[index % len(PERSON_COLORS)]


@socketio.on("connect")
def handle_connect():
    print("Cliente conectado")
    emit("scene_state", scene_state)


@socketio.on("disconnect")
def handle_disconnect():
    print("Cliente desconectado")


@socketio.on("join_arvr")
def handle_join_arvr():
    emit("scene_state", scene_state)


@socketio.on("cv_frame")
def handle_cv_frame(data):
    """
    Recebe frame da câmera do celular/navegador.
    Detecta rostos e atualiza objetos no mundo VR.
    """
    if face_cascade.empty():
        emit("cv_result", {
            "ok": False,
            "error": "Classificador de rosto não carregado."
        })
        return

    image_data = data.get("image")
    if not image_data:
        emit("cv_result", {
            "ok": False,
            "error": "Imagem não enviada."
        })
        return

    frame = decode_base64_image(image_data)
    if frame is None:
        emit("cv_result", {
            "ok": False,
            "error": "Falha ao decodificar a imagem."
        })
        return

    frame_height, frame_width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    people = []
    active_ids = []

    # Ordena da esquerda para a direita para manter IDs mais estáveis visualmente
    faces = sorted(faces, key=lambda f: f[0])

    for index, (x, y, w, h) in enumerate(faces):
        mapped = map_face_to_vr((x, y, w, h), frame_width, frame_height)

        person_id = f"person_{index + 1}"
        person_name = f"Pessoa {index + 1}"
        person_color = get_person_color(index)

        active_ids.append(person_id)

        person = {
            "id": person_id,
            "name": person_name,
            "color": person_color,
            "x": int(x),
            "y": int(y),
            "w": int(w),
            "h": int(h),
            "cx": mapped["cx"],
            "cy": mapped["cy"],
            "vr_x": mapped["vr_x"],
            "vr_y": mapped["vr_y"],
            "vr_z": mapped["vr_z"],
            "scale": mapped["scale"]
        }
        people.append(person)

        # Se já existia avatar antes, suaviza o movimento
        previous_object = scene_state["objects"].get(person_id)

        if previous_object:
            prev_pos = previous_object.get("position", {})
            prev_scale = previous_object.get("scale", 1.0)

            smooth_x = lerp(prev_pos.get("x", person["vr_x"]), person["vr_x"], 0.35)
            smooth_y = lerp(prev_pos.get("y", person["vr_y"]), person["vr_y"], 0.35)
            smooth_z = lerp(prev_pos.get("z", person["vr_z"]), person["vr_z"], 0.35)
            smooth_scale = lerp(prev_scale, person["scale"], 0.35)
        else:
            smooth_x = person["vr_x"]
            smooth_y = person["vr_y"]
            smooth_z = person["vr_z"]
            smooth_scale = person["scale"]

        # Atualiza estado global da cena
        scene_state["objects"][person_id] = {
            "id": person_id,
            "type": "avatar",
            "name": person_name,
            "position": {
                "x": smooth_x,
                "y": smooth_y,
                "z": smooth_z
            },
            "scale": smooth_scale,
            "color": person_color
        }

    # Remove objetos de pessoas que não estão mais visíveis
    ids_to_remove = []
    for object_id in list(scene_state["objects"].keys()):
        if object_id.startswith("person_") and object_id not in active_ids:
            ids_to_remove.append(object_id)

    for object_id in ids_to_remove:
        del scene_state["objects"][object_id]

    # Envia resultado para a interface CV
    emit("cv_result", {
        "ok": True,
        "people": people,
        "count": len(people),
        "frame_width": frame_width,
        "frame_height": frame_height
    })

    # Envia atualização para o mundo VR
    socketio.emit("scene_state", scene_state)


if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=5000, debug=True)
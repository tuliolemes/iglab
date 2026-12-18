"""
Controlador Ao Vivo do CS2 via NetCon TCP (-netconport 2121) - IGLab.

Usa conexoes TCP curtas e limpas em 127.0.0.1:2121 para nunca saturar o buffer
de logs do console Source 2.

Pontos verificados ao vivo no CS2 (modo -tools, build 14200):
- Em modo -tools o CS2 so redesenha a janela que tem foco. Sem foco o jogo
  avanca, mas a imagem (e o espelho no navegador) fica congelada ate alguem
  clicar na janela. "r_always_render_all_windows 1" faz ele desenhar sempre.
  Essa cvar nao e salva no config, por isso vai junto em todo envio.
- No CS2 os numeros de spec_mode mudaram em relacao ao CS:GO:
  2 = primeira pessoa, 3 = terceira pessoa, 4 = camera livre.
  O antigo "spec_mode 4" deixava a camera livre e o spec_player nao tinha efeito.
- spec_player "<nome>" funciona; por slot o numero nao bate com a ordem dos
  jogadores. Jogador morto nao pode ser assistido (o CS2 ignora o comando).
- demo_gototick faz uma atualizacao completa que zera o alvo da camera, entao
  o spec_player so e enviado depois de "Demo Skipping finished".
- Com a demo pausada o pulo para no meio ("Skipping paused after 2500 messages");
  o pulo roda com demo_resume e a pausa vem depois.
- Comandos enviados na mesma conexao que esperou o pulo sao ignorados; o POV e a
  pausa vao numa conexao nova.

Configuracao no CS2 Windows (Steam -> Propriedades -> Conteudo adicional: Workshop Tools):
    -tools -insecure -netconport 2121 -windowed -w 1280 -h 720
"""

from __future__ import annotations

import re
import socket
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 2121
LAUNCH_OPTIONS = "-tools -insecure -netconport 2121 -windowed -w 1280 -h 720"

# Mantem a janela do CS2 desenhando mesmo sem foco (espelho ao vivo no navegador)
PRIME_CMDS = ["engine_no_focus_sleep 0", "r_always_render_all_windows 1"]

# Valores de spec_mode no CS2 (Source 2)
SPEC_MODE_IN_EYE = 2
SPEC_MODE_CHASE = 3
SPEC_MODE_ROAMING = 4

# Tempo maximo esperando o CS2 terminar de pular para o tick pedido
SKIP_TIMEOUT_SEC = 10.0
_SKIP_DONE_RE = re.compile(r"Demo Skipping finished at tick (\d+)")


def _sanitize_arg(text: str) -> str:
    """Remove caracteres de controle ou aspas que possam quebrar comandos do console Source 2."""
    return re.sub(r'["\r\n;]+', "", str(text or "")).strip()


def _spec_cmds(player_name: str | None, first_person: bool = True) -> list[str]:
    safe = _sanitize_arg(player_name or "")
    if not safe:
        return []
    cmds = [f"spec_mode {SPEC_MODE_IN_EYE}"] if first_person else []
    cmds.append(f'spec_player "{safe}"')
    return cmds


class CS2NetConClient:
    """Cliente TCP thread-safe com conexoes limpas por comando para o NetCon do CS2."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, timeout: float = 0.6) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._lock = threading.Lock()
        self._last_demo: str | None = None
        self._seq: int = 0
        # Pulo em andamento: {"seq": int, "playing": bool}. Play/Pause clicado durante o
        # pulo so muda como ele termina, sem cancelar o POV pendente.
        self._pending: dict[str, Any] | None = None
        self._pending_lock = threading.Lock()
        self._last_skip_done = True

    def _offline(self, exc: OSError) -> dict[str, Any]:
        return {
            "ok": False,
            "connected": False,
            "sent": [],
            "error": f"CS2 NetCon nao respondeu em {self.host}:{self.port} ({exc})",
        }

    def status(self) -> dict[str, Any]:
        try:
            with socket.create_connection((self.host, self.port), timeout=self.timeout) as s:
                s.settimeout(0.25)
                s.sendall(("\r\n".join(PRIME_CMDS) + "\r\n").encode("utf-8"))
            return {
                "connected": True,
                "host": self.host,
                "port": self.port,
                "last_demo": self._last_demo,
                "launch_options": LAUNCH_OPTIONS,
                "error": None,
            }
        except OSError as exc:
            return {
                "connected": False,
                "host": self.host,
                "port": self.port,
                "last_demo": self._last_demo,
                "launch_options": LAUNCH_OPTIONS,
                "error": str(exc),
            }

    def send(self, commands: list[str] | str) -> dict[str, Any]:
        cmd_list = [commands] if isinstance(commands, str) else [c for c in commands if c and c.strip()]
        if not cmd_list:
            return {"ok": True, "connected": True, "sent": [], "error": None}

        cmd_list = [*PRIME_CMDS, *cmd_list]
        payload = ("\r\n".join(c.strip() for c in cmd_list) + "\r\n").encode("utf-8")
        with self._lock:
            try:
                with socket.create_connection((self.host, self.port), timeout=self.timeout) as s:
                    s.settimeout(0.3)
                    s.sendall(payload)
                return {"ok": True, "connected": True, "sent": cmd_list, "error": None}
            except OSError as exc:
                return self._offline(exc)

    def load_demo(self, demo_path: Path) -> dict[str, Any]:
        self._seq += 1
        with self._pending_lock:
            self._pending = None
            self._last_skip_done = True
        posix_path = demo_path.resolve().as_posix()
        res = self.send([f'playdemo "{posix_path}"'])
        if res.get("ok"):
            self._last_demo = demo_path.name
        return res

    def goto_tick(
        self,
        tick: int,
        playing: bool | None = None,
        player_name: str | None = None,
        speed: float | None = None,
    ) -> dict[str, Any]:
        """Pula para o tick e, so depois que o CS2 terminar o pulo, aplica POV e play/pause.

        playing=False deixa pausado no tick; True/None deixa rodando.
        """
        self._seq += 1
        my_seq = self._seq
        target_tick = max(0, int(tick))

        first: list[str] = [*PRIME_CMDS]
        if speed is not None:
            spd = max(0.25, min(4.0, float(speed)))
            first.append(f"demo_timescale {spd:.2f}")
        # Com a demo pausada o CS2 para o pulo no meio ("Skipping paused after 2500
        # messages") e nunca termina, por isso o pulo sempre roda com a demo tocando
        first.append(f"demo_gototick {target_tick}")
        first.append("demo_resume")

        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
            sock.settimeout(0.35)
            sock.sendall(("\r\n".join(first) + "\r\n").encode("utf-8"))
        except OSError as exc:
            return self._offline(exc)

        with self._pending_lock:
            self._pending = {"seq": my_seq, "playing": playing is not False, "spec": _spec_cmds(player_name)}
            # Se o pulo anterior ainda nao terminou, o CS2 so anuncia este depois dele
            queued = not self._last_skip_done
            self._last_skip_done = False

        def _wait_skip_then_apply() -> None:
            start = time.monotonic()
            deadline = start + SKIP_TIMEOUT_SEC
            buf = ""
            saw_skip = False
            try:
                while time.monotonic() < deadline and self._seq == my_seq:
                    # Pulo para o tick atual: o CS2 nao anuncia nada, entao segue direto
                    if not saw_skip and not queued and time.monotonic() - start > 0.6:
                        break
                    try:
                        chunk = sock.recv(4096)
                        if not chunk:
                            break
                        buf = (buf + chunk.decode("utf-8", errors="ignore"))[-8192:]
                        saw_skip = saw_skip or "Demo Skipping" in buf
                        # O CS2 enfileira pulos seguidos: so vale o "finished" do tick pedido,
                        # nao o de um pulo anterior (ex.: inicio do round antes do lance)
                        done = [int(n) for n in _SKIP_DONE_RE.findall(buf)]
                        if any(abs(n - target_tick) <= 2 for n in done):
                            break
                    except socket.timeout:
                        continue
                    except OSError:
                        break
            finally:
                try:
                    sock.close()
                except OSError:
                    pass
            if self._seq == my_seq:
                self._last_skip_done = True
            # Um pulo mais novo assume o controle. O estado final (play/pause e POV) e lido
            # agora, porque o usuario pode ter clicado em Play/Pause ou num jogador durante o pulo.
            with self._pending_lock:
                pend = self._pending if self._pending and self._pending["seq"] == my_seq else None
                if pend:
                    self._pending = None
            if pend is None or self._seq != my_seq:
                return
            spec = pend["spec"]
            if pend["playing"]:
                after = [*spec]
            else:
                after = ["demo_pause", *spec]
                if spec:
                    # Avanca 1 tick para o CS2 aplicar e desenhar o POV com a demo pausada
                    after.append("demo_step_tick 1")
            # Precisa ser numa conexao nova: na mesma conexao do pulo o CS2 ignora os comandos.
            if after:
                self.send(after)

        threading.Thread(target=_wait_skip_then_apply, daemon=True).start()
        return {"ok": True, "connected": True, "sent": first, "error": None}

    def _update_pending(self, **changes: Any) -> bool:
        """Se ha um pulo em andamento, guarda a mudanca para aplicar no fim dele."""
        with self._pending_lock:
            if self._pending is None or self._pending["seq"] != self._seq:
                return False
            self._pending.update(changes)
            return True

    def spec_player(self, player_name: str, first_person: bool = True, paused: bool = False) -> dict[str, Any]:
        cmds = _spec_cmds(player_name, first_person)
        if not cmds:
            return {"ok": False, "connected": True, "sent": [], "error": "Jogador invalido"}
        # Durante um pulo o CS2 zera a camera no fim dele; o POV vai junto com o fim do pulo
        if self._update_pending(spec=cmds):
            return {"ok": True, "connected": True, "sent": [], "error": None}
        # Com a demo pausada o CS2 so aplica a troca de camera quando roda 1 tick
        if paused:
            cmds.append("demo_step_tick 1")
        return self.send(cmds)

    def set_playback(self, playing: bool, speed: float | None = None, tick: int | None = None) -> dict[str, Any]:
        if tick is not None:
            return self.goto_tick(tick, playing=playing, speed=speed)
        cmds: list[str] = []
        if speed is not None:
            spd = max(0.25, min(4.0, float(speed)))
            cmds.append(f"demo_timescale {spd:.2f}")
        # Pausar no meio de um pulo faria o CS2 parar o pulo pela metade;
        # entao so muda como o pulo termina
        if not self._update_pending(playing=playing):
            cmds.append("demo_resume" if playing else "demo_pause")
        return self.send(cmds) if cmds else {"ok": True, "connected": True, "sent": [], "error": None}

    def set_camera(self, mode: str, paused: bool = False) -> dict[str, Any]:
        mode_map = {
            "in_eye": [f"spec_mode {SPEC_MODE_IN_EYE}"],
            "chase": [f"spec_mode {SPEC_MODE_CHASE}"],
            "free": [f"spec_mode {SPEC_MODE_ROAMING}"],
            "xray_on": ["spec_show_xray 1"],
            "xray_off": ["spec_show_xray 0"],
            "next": ["spec_next"],
            "prev": ["spec_prev"],
        }
        cmds = mode_map.get(mode)
        if not cmds:
            return {"ok": False, "connected": True, "sent": [], "error": f"Modo desconhecido: {mode}"}
        full = [*cmds]
        if paused:
            full.append("demo_step_tick 1")
        return self.send(full)


netcon_client = CS2NetConClient()

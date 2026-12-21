"""Tkinter Spin & Go client: human player against two copies of the trained model."""
from __future__ import annotations
import queue
import random
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import yaml

from .agents.neural_agent import SearchNeuralAgent
from .environment.cards import card_name, rank_hand
from .environment.game import Tournament, TournamentConfig
from .environment.positions import seat_positions
from .environment.action_space import Action, ActionKind
from .models.network import PositionAwareTransformerCFR
from .training.trainer import load_checkpoint

BG = "#091a15"
TABLE = "#0d6046"
GOLD = "#e9c66b"
WHITE = "#faf8f0"
RED_SUITS = {"h", "d"}
SUIT_SYMBOLS = {"c":"♣", "d":"♦", "h":"♥", "s":"♠"}


def project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


def load_config(root: Path) -> TournamentConfig:
    with (root / "configs" / "environment.yaml").open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["blind_schedule"] = tuple(tuple(x) for x in raw["blind_schedule"])
    raw["payouts"] = tuple(raw["payouts"])
    return TournamentConfig(**raw)


class SpinLabWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SpinLab — Spin & Go 3-Max")
        self.root.geometry("1050x760")
        self.root.minsize(900, 660)
        self.root.configure(bg=BG)
        self.project = project_root()
        self.chip_images: dict[int, tk.PhotoImage] = {}
        self.small_chip_images: dict[int, tk.PhotoImage] = {}
        for denom in (1, 5, 10, 25, 50, 100):
            image_path = self.project / "assets" / f"chip_{denom}.png"
            if image_path.exists():
                self.chip_images[denom] = tk.PhotoImage(file=str(image_path)).subsample(5, 5)
                self.small_chip_images[denom] = tk.PhotoImage(file=str(image_path)).subsample(8, 8)
        self.events: queue.Queue = queue.Queue()
        self.answer: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.busy = False
        self.done = False
        self.game: Tournament | None = None
        self.seat_labels = ["Você", "SpinLab IA 1", "SpinLab IA 2"]
        self.last_board: tuple[int, ...] = ()
        self.last_obs: dict | None = None
        self.last_revealed: dict[int, tuple[str,...]] = {}
        self.my_hole: tuple[int,...] | None = None
        self.action_log: list[str] = []
        self.display_stacks = [500,500,500]
        self.display_pot = 0
        self.blinds = (5, 10)
        self.button = -1
        self.position_labels = ["BTN", "SB", "BB"]
        self.tournament_history: list[dict] = []
        self.street_paid = {"preflop": 0, "flop": 0, "turn": 0, "river": 0}
        self.display_street = "preflop"
        self.street_bets_display = [0, 0, 0]
        self.seed = random.randrange(1, 2**31)
        self._build()
        self.root.after(100, self._poll_events)

    def _build(self):
        header = tk.Frame(self.root, bg=BG, padx=22, pady=16)
        header.pack(fill="x")
        tk.Label(header, text="SPINLAB", fg=GOLD, bg=BG, font=("Segoe UI", 23, "bold")).pack(side="left")
        tk.Label(header, text="Spin & Go  •  3 jogadores", fg=WHITE, bg=BG, font=("Segoe UI", 13)).pack(side="left", padx=16, pady=(8, 0))
        self.start_button = tk.Button(header, text="Novo torneio", command=self.start_tournament,
                                      bg=GOLD, fg="#17231d", activebackground="#ffe08a", relief="flat",
                                      font=("Segoe UI", 11, "bold"), padx=16, pady=8)
        self.start_button.pack(side="right")
        self.history_button = tk.Button(header, text="▤ Histórico", command=self.show_history,
                                         bg="#244c3b", fg=WHITE, activebackground="#347455",
                                         relief="flat", font=("Segoe UI", 10, "bold"), padx=12, pady=8)
        self.history_button.pack(side="right", padx=(0, 10))

        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0, height=420)
        self.canvas.pack(fill="both", expand=True, padx=14)
        self.canvas.bind("<Configure>", lambda _event: self._draw_table())

        self.status = tk.StringVar(value="Pronto para jogar • clique em ‘Novo torneio’ para começar")
        tk.Label(self.root, textvariable=self.status, fg=WHITE, bg=BG, font=("Segoe UI", 11), anchor="w").pack(fill="x", padx=26, pady=(4, 6))
        self.action_log_text = tk.StringVar(value="Histórico da mão aparecerá aqui.")
        tk.Label(self.root, textvariable=self.action_log_text, fg="#c9dbd1", bg="#14271f", font=("Consolas", 9),
                 justify="left", anchor="w", height=4, wraplength=980, padx=8, pady=5).pack(fill="x", padx=22, pady=2)
        self.action_frame = tk.Frame(self.root, bg=BG, padx=20, pady=10)
        self.action_frame.pack(fill="x")
        self.hint = tk.Label(self.root, text="Suas cartas aparecem apenas quando é sua vez.", fg="#aac4b5", bg=BG, font=("Segoe UI", 9))
        self.hint.pack(anchor="w", padx=26, pady=(0, 12))
        self._draw_table()

    def _draw_table(self):
        if not hasattr(self, "canvas"):
            return
        c = self.canvas
        c.delete("all")
        w = max(c.winfo_width(), 850)
        h = max(c.winfo_height(), 390)
        c.create_oval(w*.105, h*.10, w*.895, h*.92, fill="#06130f", outline="#06130f", width=5)
        c.create_oval(w*.115, h*.115, w*.885, h*.895, fill=TABLE, outline=GOLD, width=3)
        c.create_oval(w*.128, h*.14, w*.872, h*.87, fill=TABLE, outline="#58a889", width=1)
        c.create_text(w*.5, h*.275, text=f"BLINDS   {self.blinds[0]} / {self.blinds[1]}", fill="#e2eadf", font=("Segoe UI", 10, "bold"))
        pot = self.display_pot
        if pot:
            self._draw_pot_chip_pile(w*.5,h*.355,pot)
        c.create_text(w*.5, h*.405, text=f"POTE   {pot}", fill=GOLD, font=("Segoe UI", 13, "bold"))
        paid = self.street_paid
        c.create_text(w*.5, h*.435,
                      text=f"PRÉ {paid['preflop']}   FLOP {paid['flop']}   TURN {paid['turn']}   RIVER {paid['river']}",
                      fill="#d4e4d9", font=("Segoe UI", 8, "bold"))
        positions = [(w*.5, h*.805), (w*.28, h*.225), (w*.72, h*.225)]
        card_w,card_h,gap=54,76,7
        start_x=(w-(5*card_w+4*gap))/2
        board_y=h*.465
        for slot in range(5):
            x=start_x+slot*(card_w+gap)
            if slot<len(self.last_board): self._draw_face_card(x,board_y,card_name(self.last_board[slot]),card_w,card_h)
            else: self._draw_empty_card(x,board_y,card_w,card_h)
        stacks = self.display_stacks
        for seat, (x, y) in enumerate(positions):
            highlighted = self.last_obs is not None and seat == 0 and self.busy
            outline = GOLD if highlighted else "#b6d5c5"
            c.create_rectangle(x-105, y-45, x+105, y+51, fill="#102b21", outline=outline, width=2)
            c.create_text(x, y-28, text=self.seat_labels[seat], fill=GOLD if highlighted else WHITE, font=("Segoe UI", 10, "bold"))
            c.create_text(x, y-8, text=f"{self.position_labels[seat]}   •   {stacks[seat]} fichas", fill="#e0e8df", font=("Segoe UI", 9, "bold"))
            chip_x=x-132 if seat!=2 else x+132
            self._draw_chip_stack(chip_x,y+20,stacks[seat],compact=True)
            revealed=self.last_revealed.get(seat,())
            if seat==0 and self.my_hole is not None:
                revealed=tuple(card_name(card) for card in self.my_hole)
            if revealed:
                for j,label in enumerate(revealed): self._draw_face_card(x-42+j*45,y+1,label,40,55)
            elif self.busy and seat>0 and self.position_labels[seat]!="OUT":
                for j in range(2): self._draw_card_back(x-42+j*45,y+1,40,55)
            if seat == 0 and self.my_hole is not None:
                hand_label = self._current_hand_label(self.my_hole, self.last_board)
                c.create_text(x, y+64, text=hand_label, fill="#f2d985", font=("Segoe UI", 9, "bold"))
        self._draw_bet_stacks(w, h)

    @staticmethod
    def _current_hand_label(hole, board):
        cards = tuple(hole) + tuple(board)
        if len(cards) < 5:
            ranks = sorted((card % 13 + 2 for card in hole), reverse=True)
            if ranks[0] == ranks[1]:
                rank = "23456789TJQKA"[ranks[0]-2]
                return f"Mão: Par de {rank}"
            names = {14:"Ás", 13:"Rei", 12:"Dama", 11:"Valete"}
            high = names.get(ranks[0], str(ranks[0]))
            return f"Mão: {high} alto"
        score = rank_hand(cards)
        labels = {8:"Straight flush", 7:"Quadra", 6:"Full house", 5:"Flush", 4:"Sequência",
                  3:"Trinca", 2:"Dois pares", 1:"Par", 0:"Carta alta"}
        return f"Mão: {labels[score[0]]}"

    def _draw_face_card(self,x,y,label,width,height,canvas=None):
        c=canvas or self.canvas; rank,suit=label[0],label[1]; color="#bb3045" if suit in RED_SUITS else "#18251f"
        c.create_rectangle(x+3,y+4,x+width+3,y+height+4,fill="#07120f",outline="")
        c.create_rectangle(x,y,x+width,y+height,fill="#fcfaf3",outline="#d9d0bd",width=1)
        c.create_rectangle(x+3,y+3,x+width-3,y+height-3,outline="#eee7d7",width=1)
        c.create_text(x+width*.24,y+height*.20,text=rank,fill=color,font=("Georgia",max(9,int(width*.25)),"bold"))
        c.create_text(x+width*.24,y+height*.39,text=SUIT_SYMBOLS[suit],fill=color,font=("Segoe UI Symbol",max(9,int(width*.24)),"bold"))
        c.create_text(x+width*.60,y+height*.61,text=SUIT_SYMBOLS[suit],fill=color,font=("Segoe UI Symbol",max(17,int(width*.50))))

    def _draw_empty_card(self,x,y,width,height):
        self.canvas.create_rectangle(x+2,y+3,x+width+2,y+height+3,fill="#08281e",outline="")
        self.canvas.create_rectangle(x,y,x+width,y+height,fill="#0c503a",outline="#a9c7b8",width=1)

    def _draw_card_back(self,x,y,width,height):
        c=self.canvas
        c.create_rectangle(x+3,y+4,x+width+3,y+height+4,fill="#07120f",outline="")
        c.create_rectangle(x,y,x+width,y+height,fill="#183653",outline="#d8bd6c",width=2)
        c.create_rectangle(x+4,y+4,x+width-4,y+height-4,outline="#9db4bb",width=1)
        c.create_polygon(x+width/2,y+8,x+width-7,y+height/2,x+width/2,y+height-8,x+7,y+height/2,
                         fill="#244c68",outline="#d8bd6c",width=1)
        c.create_text(x+width/2,y+height/2,text="✦",fill="#f0d988",font=("Segoe UI Symbol",max(9,int(width*.30))))

    def _draw_chip_stack(self,cx,cy,amount,compact=False):
        if amount<=0: return
        colors={100:"#c44451",50:"#3478b8",25:"#318a68",10:"#7e61a8",5:"#c58a37",1:"#dad2bd"}
        chip_w,chip_h=(34,12) if compact else (42,15)
        unit=5 if compact else 7
        remaining=int(amount); depth=0
        for denom,color in colors.items():
            count=remaining//denom; remaining%=denom
            for _ in range(min(count,18-depth)):
                top=cy-depth*unit
                self.canvas.create_oval(cx-chip_w/2,top-chip_h/2,cx+chip_w/2,top+chip_h/2,
                                        fill=color,outline="#f3e8c7",width=1)
                self.canvas.create_line(cx-chip_w*.33,top,cx+chip_w*.33,top,fill="#fff8e5",width=1)
                depth+=1
                if depth>=18: break
            if depth>=18: break

    def _draw_pot_chip_pile(self, cx, cy, amount):
        if not self.small_chip_images:
            self._draw_chip_stack(cx, cy, amount, compact=True)
            return
        chips = self._chip_denominations(amount, limit=12)
        for index, denom in enumerate(chips):
            image = self.small_chip_images.get(denom, self.small_chip_images.get(1))
            column = index % 4
            row = index // 4
            self.canvas.create_image(cx+(column-1.5)*11, cy-row*5, image=image)

    @staticmethod
    def _chip_denominations(amount: int, limit: int = 6):
        remaining = max(0, int(amount))
        chips = []
        for denom in (100, 50, 25, 10, 5, 1):
            count, remaining = divmod(remaining, denom)
            chips.extend([denom] * min(count, limit-len(chips)))
            if len(chips) >= limit:
                break
        return chips

    def _draw_bet_stacks(self, width, height):
        if not self.chip_images:
            return
        spots = [(width*.20, height*.69), (width*.18, height*.39), (width*.82, height*.39)]
        for seat, amount in enumerate(self.street_bets_display):
            if amount <= 0:
                continue
            cx, cy = spots[seat]
            chips = self._chip_denominations(amount)
            step = min(21, 105/max(1, len(chips)-1)) if len(chips) > 1 else 0
            start = cx-(len(chips)-1)*step/2
            for index, denom in enumerate(chips):
                image = self.chip_images.get(denom, self.chip_images.get(1))
                self.canvas.create_image(start+index*step, cy, image=image)
            self.canvas.create_text(cx, cy-23, text=f"APOSTA  {amount}", fill="#fff1c3",
                                    font=("Segoe UI", 8, "bold"))

    def _prepare_display_street(self, street: str):
        if street not in self.street_paid:
            return
        if street != self.display_street:
            self.display_street = street
            self.street_bets_display = [0, 0, 0]
            self._draw_table()

    def _animate_bet(self, seat: int, amount: int, street: str):
        """Animate chips from a seat into the pot, and track paid chips by street."""
        if amount <= 0 or street not in self.street_paid:
            return
        self._prepare_display_street(street)
        self.street_paid[street] += amount
        self.street_bets_display[seat] += amount
        self.display_pot += amount
        if 0 <= seat < len(self.display_stacks):
            self.display_stacks[seat] = max(0, self.display_stacks[seat] - amount)
        c = self.canvas
        w, h = max(c.winfo_width(), 850), max(c.winfo_height(), 390)
        positions = [(w*.5, h*.805), (w*.28, h*.225), (w*.72, h*.225)]
        start_x, start_y = positions[seat]
        end_x, end_y = [(w*.20,h*.69),(w*.18,h*.39),(w*.82,h*.39)][seat]
        chip_denoms = self._chip_denominations(amount, limit=4)
        if not chip_denoms:
            chip_denoms = [1]
        tokens = []
        for index, denom in enumerate(chip_denoms):
            image = self.chip_images.get(denom, self.chip_images.get(1))
            if image:
                tokens.append((c.create_image(start_x+(index-(len(chip_denoms)-1)/2)*8, start_y,
                                              image=image, tags="bet_animation"),
                               start_x+(index-(len(chip_denoms)-1)/2)*8))
        steps = 12
        def tick(step=0):
            if not c.winfo_exists():
                return
            if step >= steps:
                for token, _start in tokens:
                    c.delete(token)
                self._draw_table()
                return
            t = (step + 1) / steps
            for token, token_start_x in tokens:
                c.coords(token, token_start_x+(end_x-token_start_x)*t,
                         start_y+(end_y-start_y)*t)
            self.root.after(24, lambda: tick(step+1))
        tick()

    def show_history(self):
        window = tk.Toplevel(self.root)
        window.title("Histórico do torneio — SpinLab")
        window.configure(bg=BG)
        window.geometry("820x700")
        tk.Label(window, text=f"Mãos do torneio ({len(self.tournament_history)})",
                 fg=GOLD, bg=BG, font=("Segoe UI", 16, "bold")).pack(anchor="w", padx=16, pady=(14, 8))
        body = tk.Frame(window, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=(0, 14))
        scroll_canvas = tk.Canvas(body, bg=BG, highlightthickness=0)
        scroll = tk.Scrollbar(body, orient="vertical", command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=scroll.set)
        scroll_canvas.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        content = tk.Frame(scroll_canvas, bg=BG)
        content_id = scroll_canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _e: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda e: scroll_canvas.itemconfigure(content_id, width=e.width))
        if not self.tournament_history:
            tk.Label(content, text="O histórico aparecerá após a primeira mão concluída.",
                     fg=WHITE, bg=BG, font=("Segoe UI", 11)).pack(anchor="w", padx=8, pady=8)
        for hand in reversed(self.tournament_history):
            winners = ", ".join(self.seat_labels[s] for s in hand.get("winners", [])) or "empate"
            panel = tk.Frame(content, bg="#14271f", padx=10, pady=8)
            panel.pack(fill="x", padx=4, pady=5)
            tk.Label(panel, text=f"MÃO {hand['hand']}  •  blinds {hand['blinds'][0]}/{hand['blinds'][1]}  •  vencedor(es): {winners}  •  pote {hand['pot']}",
                     fg=GOLD, bg="#14271f", font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")
            visual = tk.Canvas(panel, height=205, bg="#0d6046", highlightthickness=0)
            visual.pack(fill="x", pady=(6, 4))
            visual.bind("<Configure>", lambda _e, cv=visual, row=hand: self._draw_history_hand(cv, row))
            self._draw_history_hand(visual, hand)
            actions = "   •   ".join(f"{self.seat_labels[a['player']]} {a['position']} [{a['street']}]: {a['action']}" for a in hand.get("actions", []))
            tk.Label(panel, text=actions or "Sem ações registradas", fg="#d0ded4", bg="#14271f",
                     font=("Segoe UI", 8), justify="left", anchor="w", wraplength=750).pack(fill="x", pady=(2, 3))
        scroll_canvas.bind_all("<MouseWheel>", lambda e: scroll_canvas.yview_scroll(int(-e.delta/120), "units"))

    def _draw_history_hand(self, canvas, hand):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 760)
        canvas.create_text(width/2, 15, text="CARTAS COMUNITÁRIAS", fill="#e8d28a", font=("Segoe UI", 8, "bold"))
        board = hand.get("board", ())
        card_w, card_h, gap = 42, 59, 6
        board_start = (width-(5*card_w+4*gap))/2
        for idx in range(5):
            x = board_start+idx*(card_w+gap)
            if idx < len(board):
                self._draw_face_card(x, 25, board[idx], card_w, card_h, canvas)
            else:
                canvas.create_rectangle(x, 25, x+card_w, 25+card_h, fill="#0a4d38", outline="#77a995")
        player_width = width/3
        positions = hand.get("positions", {})
        hole_cards = hand.get("hole_cards", hand.get("revealed_holes", {}))
        for seat in range(3):
            x0 = seat*player_width
            pos = positions.get(seat, positions.get(str(seat), "OUT"))
            canvas.create_text(x0+player_width/2, 103, text=f"{self.seat_labels[seat]}  •  {pos}",
                               fill=WHITE, font=("Segoe UI", 9, "bold"))
            cards = hole_cards.get(seat, hole_cards.get(str(seat), ()))
            if cards:
                first_x = x0+player_width/2-card_w-gap/2
                self._draw_face_card(first_x, 117, cards[0], card_w, card_h, canvas)
                self._draw_face_card(first_x+card_w+gap, 117, cards[1], card_w, card_h, canvas)
            else:
                canvas.create_text(x0+player_width/2, 145, text="Não recebeu cartas", fill="#bfd0c5", font=("Segoe UI", 8))

    def start_tournament(self):
        if self.busy:
            return
        checkpoint = self.project / "checkpoints" / "position_aware_transformer_cfr_v2.pt"
        if not checkpoint.exists():
            messagebox.showerror("Modelo não encontrado", f"Não achei o checkpoint treinado em:\n{checkpoint}")
            return
        try:
            config = load_config(self.project)
            model = PositionAwareTransformerCFR()
            payload = load_checkpoint(checkpoint, model)
            model.eval()
        except Exception as exc:
            messagebox.showerror("Falha ao carregar o modelo", str(exc))
            return
        # A fresh seed per tournament prevents the initial deck/button runout
        # from repeating whenever the user starts another tournament.
        previous_seed = self.seed
        self.seed = random.randrange(1, 2**31)
        while self.seed == previous_seed:
            self.seed = random.randrange(1, 2**31)
        self.game = Tournament(config, self.seed)
        self.ais = [SearchNeuralAgent(model, device="cpu", deterministic=True) for _ in range(2)]
        self.busy = True
        self.done = False
        self.last_obs = None
        self.last_board = ()
        self.last_revealed = {}
        self.tournament_history = []
        self.street_paid = {"preflop": 0, "flop": 0, "turn": 0, "river": 0}
        self.display_street = "preflop"
        self.street_bets_display = [0, 0, 0]
        self.action_log.clear()
        self._refresh_action_log()
        self.display_stacks = self.game.stacks[:]
        self.display_pot = 0
        self.my_hole = None
        self.start_button.configure(state="disabled")
        self.status.set(f"Torneio iniciado • checkpoint treinado por {payload.get('episodes', '?')} episódios • seed {self.seed}")
        self.hint.configure(text="Aguarde sua vez. As duas adversárias usam a política neural carregada do checkpoint.")
        self._clear_actions()
        self._draw_table()
        self.worker = threading.Thread(target=self._run_tournament, daemon=True)
        self.worker.start()

    def _run_tournament(self):
        try:
            while not self.game.finished:
                alive = [i for i, stack in enumerate(self.game.stacks) if stack > 0]
                button = self.game._next_alive(self.game.button, alive)
                blinds = self.game.current_blinds()
                positions = seat_positions(button, alive)
                self.events.put(("hand_start", {"hand": self.game.hands+1, "button": button, "blinds": blinds, "ante": self.game.config.ante, "positions": positions, "stacks": self.game.stacks[:]}))
                policies = [self._human_policy, self._ai_policy(1), self._ai_policy(2)]
                hand = self.game.play_hand(policies)
                ack=threading.Event()
                self.events.put(("hand_end", (hand,ack)))
                ack.wait()
            self.events.put(("tournament_end", self.game.result()))
        except BaseException as exc:
            self.events.put(("error", str(exc)))

    def _human_policy(self, obs, legal):
        request = {"observation": obs, "legal": legal, "ready": threading.Event(), "choice": None}
        self.events.put(("human_turn", request))
        request["ready"].wait()
        return request["choice"]

    def _ai_policy(self, seat):
        def act(obs, legal):
            action = self.ais[seat-1].act(obs, legal)
            ack=threading.Event()
            paid = max(0, action.amount - obs["street_bets"][seat]) if action.kind in (ActionKind.CALL, ActionKind.BET, ActionKind.RAISE, ActionKind.ALL_IN) else 0
            info = {"seat": seat, "position": obs["position_name"], "street": obs["street"], "pot": obs["pot"], "action": str(action), "paid": paid, "board": obs["board"], "stacks":self._stacks_from_observation(seat,obs), "ack":ack}
            self.events.put(("ai_action", info))
            ack.wait()
            return action
        act.agent = self.ais[seat-1]
        return act

    def _stacks_from_observation(self,actor,obs):
        stacks=[0,0,0]; stacks[actor]=obs["stack"]
        others=[seat for seat in range(3) if seat!=actor]
        for seat,value in zip(others,obs["opponent_stacks"]): stacks[seat]=value
        return stacks

    def _append_action(self,line):
        self.action_log.append(line)
        self.action_log=self.action_log[-10:]
        self._refresh_action_log()

    def _refresh_action_log(self):
        self.action_log_text.set("\n".join(self.action_log) if self.action_log else "Histórico da mão aparecerá aqui.")

    def _poll_events(self):
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "hand_start":
                    self.button = data["button"]
                    self.blinds = data["blinds"]
                    self.position_labels = [data["positions"].get(i,"OUT") for i in range(3)]
                    self.last_board = ()
                    self.last_obs = None
                    self.last_revealed = {}
                    self.my_hole = None
                    self.display_pot = 0
                    self.street_paid = {"preflop": 0, "flop": 0, "turn": 0, "river": 0}
                    self.display_street = "preflop"
                    self.street_bets_display = [0, 0, 0]
                    self.display_stacks = data["stacks"][:]
                    for seat, role in enumerate(self.position_labels):
                        if role == "OUT" or self.display_stacks[seat] <= 0:
                            continue
                        blind_amount = data["ante"]
                        if "SB" in role:
                            blind_amount += self.blinds[0]
                        if "BB" in role:
                            blind_amount += self.blinds[1]
                        posted = min(self.display_stacks[seat], blind_amount)
                        self.display_stacks[seat] -= posted
                        self.street_bets_display[seat] = posted
                        self.display_pot += posted
                        self.street_paid["preflop"] += posted
                    self.action_log.clear()
                    self._append_action(f"— Mão {data['hand']} • BTN {self.position_labels.index('BTN') if 'BTN' in self.position_labels else self.position_labels.index('BTN/SB')} • blinds {self.blinds[0]}/{self.blinds[1]} —")
                    self.status.set(f"Mão {data['hand']} • blinds {self.blinds[0]}/{self.blinds[1]} • botão: {self.seat_labels[self.button]}")
                    self._draw_table()
                elif kind == "human_turn":
                    self._prepare_display_street(data["observation"]["street"])
                    self.last_obs = data["observation"]
                    self.last_board = tuple(data["observation"]["board"])
                    self.my_hole = tuple(data["observation"]["hole"])
                    self.display_pot = data["observation"]["pot"]
                    self.display_stacks = self._stacks_from_observation(0,data["observation"])
                    self.status.set(f"Sua vez • posição {self.last_obs['position_name']} • {self.last_obs['street']} • pote {self.last_obs['pot']} • pagar {self.last_obs['to_call']}")
                    self.hint.configure(text="Escolha uma ação legal. Suas cartas privadas não são enviadas aos agentes adversários.")
                    self._show_actions(data)
                    self._draw_table()
                elif kind == "ai_action":
                    self._prepare_display_street(data["street"])
                    self.last_board = tuple(data["board"])
                    if data["paid"]:
                        self._animate_bet(data["seat"], data["paid"], data["street"])
                    self.display_stacks = data["stacks"]
                    self.display_stacks[data["seat"]] = max(0, self.display_stacks[data["seat"]] - data["paid"])
                    self.display_pot = max(self.display_pot, data["pot"] + data["paid"])
                    line=f"{self.seat_labels[data['seat']]} ({data['position']}) • {data['street']}: {data['action']} • pote {data['pot']}"
                    self._append_action(line)
                    self.status.set(f"Acompanhando a mão • {line}")
                    if not data["paid"]:
                        self._draw_table()
                    self.root.after(600,data["ack"].set)
                elif kind == "hand_end":
                    data,ack=data
                    self.tournament_history.append(data.copy())
                    self.last_obs = None
                    self.last_revealed = {int(seat):cards for seat,cards in data.get("revealed_holes",{}).items()}
                    self.last_board = tuple(data["board_ids"])
                    self.display_stacks = data["stacks_after"][:]
                    self.display_pot = data["pot"]
                    self.street_bets_display = [0, 0, 0]
                    self._clear_actions()
                    winner_names=", ".join(self.seat_labels[i] for i in data["winners"])
                    self.status.set(f"Mão {data['hand']} • pote {data['pot']} • vencedor(es): {winner_names or 'empate'} • stacks {data['stacks_after']}")
                    self._append_action(f"Fim da mão {data['hand']} • vencedores: {winner_names or 'empate'} • stacks {data['stacks_after']}")
                    for seat,cards in self.last_revealed.items(): self._append_action(f"Showdown {self.seat_labels[seat]}: {' '.join(cards)}")
                    self._draw_table()
                    self.root.after(1500,ack.set)
                elif kind == "tournament_end":
                    self.busy = False
                    self.done = True
                    self.start_button.configure(state="normal", text="Novo torneio")
                    place = data["places"].index(0)+1
                    fraction = data["payout_fractions"][0]
                    self.status.set(f"Torneio encerrado • você ficou em {place}º • prêmio {fraction:.0%}")
                    self.hint.configure(text="Clique em ‘Novo torneio’ para jogar novamente com outro seed.")
                    self._draw_table()
                elif kind == "error":
                    self.busy = False
                    self.start_button.configure(state="normal")
                    messagebox.showerror("Erro durante a partida", data)
                self.events.task_done()
        except queue.Empty:
            pass
        self.root.after(80, self._poll_events)

    def _show_actions(self, request):
        self._clear_actions()
        button_row = tk.Frame(self.action_frame, bg=BG)
        button_row.pack(fill="x")
        for i, action in enumerate(request["legal"], 1):
            button = tk.Button(button_row, text=f"{i}. {action}",
                               command=lambda a=action, r=request: self._choose(a, r),
                               bg="#244c3b", fg=WHITE, activebackground="#347455", activeforeground=WHITE,
                               relief="flat", font=("Segoe UI", 10, "bold"), padx=12, pady=9)
            button.pack(side="left", padx=4, pady=4)
        obs = request["observation"]
        stack = obs["stack"]
        street_bet = obs["street_bets"][0]
        to_call = obs["to_call"]
        current_bet = obs["current_bet"]
        if to_call == 0 and current_bet == 0:
            low, high = street_bet + max(1, obs["min_raise"]), street_bet + stack
            label, kind = "Aposta personalizada", ActionKind.BET
        else:
            low, high = current_bet + max(1, obs["min_raise"]), street_bet + stack
            label, kind = "Raise para", ActionKind.RAISE
        if low <= high:
            custom = tk.Frame(self.action_frame, bg=BG)
            custom.pack(fill="x", anchor="w", padx=4, pady=(2, 5))
            tk.Label(custom, text=f"{label} (mín. {low}, máx. {high} fichas):", fg="#d6e4dc",
                     bg=BG, font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 8))
            amount = tk.Spinbox(custom, from_=low, to=high, increment=1, width=9,
                                font=("Segoe UI", 10), justify="center")
            amount.delete(0, "end")
            amount.insert(0, str(low))
            amount.pack(side="left", padx=4)
            tk.Button(custom, text="Confirmar tamanho", command=lambda r=request, a=amount, k=kind: self._choose_custom(r, a, k),
                      bg=GOLD, fg="#17231d", relief="flat", font=("Segoe UI", 9, "bold"), padx=10, pady=5).pack(side="left", padx=5)

    def _choose_custom(self, request, amount_widget, kind):
        try:
            amount = int(amount_widget.get())
        except ValueError:
            messagebox.showerror("Tamanho inválido", "Digite um valor inteiro de fichas.")
            return
        obs = request["observation"]
        target = amount if kind == ActionKind.RAISE else obs["street_bets"][0] + amount
        self._choose(Action(kind, target), request)

    def _choose(self, action, request):
        if request["ready"].is_set():
            return
        request["choice"] = action
        request["ready"].set()
        self.status.set(f"Você escolheu {action}. Aguardando os adversários…")
        self._append_action(f"Você ({request['observation']['position_name']}) • {request['observation']['street']}: {action}")
        paid = max(0, action.amount - request["observation"]["street_bets"][0]) if action.kind in (ActionKind.CALL, ActionKind.BET, ActionKind.RAISE, ActionKind.ALL_IN) else 0
        if paid:
            self._animate_bet(0, paid, request["observation"]["street"])
        if action.kind == ActionKind.FOLD:
            self.hint.configure(text="Você deu fold nesta mão. Os adversários continuam até o fim da mão; o torneio segue até restar um jogador.")
        self._clear_actions()

    def _clear_actions(self):
        for child in self.action_frame.winfo_children():
            child.destroy()


def main():
    root = tk.Tk()
    SpinLabWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()

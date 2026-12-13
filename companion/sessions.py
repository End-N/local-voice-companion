"""Saved conversations: one JSON file per chat in chats/, plus the windows to
browse, continue and delete them.

Part of CompanionGUI (see gui.py); it uses the app's shared state."""

import os
import re
import json
import threading
from datetime import datetime
from tkinter import messagebox

import customtkinter as ctk


class SessionsMixin:
    SESSIONS_FOLDER = "chats"

    def _start_new_session_file(self):
        """Picks a new session file. Every 'New chat' gets its own file, so the
        'chats/' folder ends up being your full conversation history, one per file."""
        os.makedirs(self.SESSIONS_FOLDER, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_session_path = os.path.join(self.SESSIONS_FOLDER, f"session_{timestamp}.json")

    # The file stores the messages plus the summary of the old part.
    def _save_session(self):
        try:
            with open(self.current_session_path, "w", encoding="utf-8") as f:
                json.dump({
                    "messages": self.history,
                    "summary": self.session_summary,
                    "summarized_index": self._summarized_index,
                }, f, ensure_ascii=False, indent=2)
        except OSError as e:
            print(f"[!] Could not save the session to disk: {e}")

    # Reads a session file. Also accepts older formats (a bare list of messages,
    # or the original Spanish keys). Returns (messages, summary, summarized_index).
    @staticmethod
    def _read_session(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):          # oldest format: messages only
            return data, "", 0
        return (data.get("messages", data.get("mensajes", [])),
                data.get("summary", data.get("resumen", "")),
                int(data.get("summarized_index", data.get("indice_resumido", 0))))

    # Window with the list of saved conversations
    def open_chat_history(self):
        folder = self.SESSIONS_FOLDER
        os.makedirs(folder, exist_ok=True)
        files = sorted(
            [f for f in os.listdir(folder) if f.endswith(".json")],
            reverse=True,  # the name includes the date, so alphabetical = chronological
        )

        window = ctk.CTkToplevel(self)
        window.title("Past chats")
        window.geometry("480x580")
        window.transient(self)

        if not files:
            ctk.CTkLabel(window, text="No saved conversations yet.", font=("Segoe UI", 13)).pack(pady=30)
            return

        # Bar with multiple selection and deletion (single, several or all)
        selection_bar = ctk.CTkFrame(window, fg_color="transparent")
        selection_bar.pack(fill="x", padx=10, pady=(10, 0))

        selection_vars = {}  # path -> BooleanVar, filled while building each row

        container = ctk.CTkScrollableFrame(window, label_text=f"{len(files)} conversation(s)")
        container.pack(fill="both", expand=True, padx=10, pady=10)

        def refresh():
            window.destroy()
            self.open_chat_history()

        def toggle_select_all():
            select_all = not (selection_vars and all(v.get() for v in selection_vars.values()))
            for var in selection_vars.values():
                var.set(select_all)

        def delete_selected():
            paths = [p for p, v in selection_vars.items() if v.get()]
            if not paths:
                messagebox.showinfo("Nothing selected", "You didn't select any conversation to delete.")
                return
            confirmed = messagebox.askyesno(
                "Delete selected conversations",
                f"Delete {len(paths)} conversation(s)?\n\n"
                f"This does NOT affect {self.persona.name}'s memory (the RAG memories stay intact); "
                "it only deletes the text history of those conversations.\n\n"
                "This can't be undone.",
                icon="warning",
            )
            if not confirmed:
                return
            self._delete_sessions(paths)
            refresh()

        def delete_all():
            confirmed = messagebox.askyesno(
                "⚠️ Delete ALL history",
                f"You're about to delete all {len(files)} saved conversations.\n\n"
                f"This does NOT reset or delete {self.persona.name}'s memory (the RAG memories "
                "in the 'memory/' folder stay intact): only the text history of your chats is deleted.\n\n"
                "This can't be undone. Continue?",
                icon="warning",
            )
            if not confirmed:
                return
            self._delete_sessions([os.path.join(folder, f) for f in files])
            refresh()

        ctk.CTkButton(selection_bar, text="☑️ All / None", width=130, fg_color="#2c3e50",
                      command=toggle_select_all).pack(side="left", padx=(0, 5))
        ctk.CTkButton(selection_bar, text="🗑️ Delete selected", width=170, fg_color="#943126",
                      hover_color="#c0392b", command=delete_selected).pack(side="left", padx=5)
        ctk.CTkButton(selection_bar, text="🗑️ Delete ALL", width=110, fg_color="#641e16",
                      hover_color="#922b21", command=delete_all).pack(side="right")

        for file_name in files:
            path = os.path.join(folder, file_name)
            try:
                data, _, _ = self._read_session(path)
            except (OSError, json.JSONDecodeError):
                continue

            messages = [m for m in data if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
            if not messages:
                continue

            first_user_message = next((m["content"] for m in messages if m["role"] == "user"), "(no text messages)")
            preview = first_user_message.strip().replace("\n", " ")
            if len(preview) > 60:
                preview = preview[:60] + "…"

            # The file name is "session_YYYYMMDD_HHMMSS.json"
            # (older files use the "sesion_" prefix)
            try:
                stamp = re.sub(r"^(session|sesion)_", "", file_name).replace(".json", "")
                readable_date = datetime.strptime(stamp, "%Y%m%d_%H%M%S").strftime("%Y-%m-%d %H:%M")
            except ValueError:
                readable_date = file_name

            row = ctk.CTkFrame(container, fg_color="transparent")
            row.pack(fill="x", pady=3)

            checked = ctk.BooleanVar(value=False)
            selection_vars[path] = checked
            ctk.CTkCheckBox(row, text="", variable=checked, width=20).pack(side="left", padx=(0, 5))

            button_text = f"🗓️ {readable_date}  ·  {len(messages)} messages\n\"{preview}\""
            btn = ctk.CTkButton(
                row, text=button_text, anchor="w", height=50,
                fg_color="#2c2c2c", hover_color="#3d3d3d",
                command=lambda p=path, w=window: self._show_session(p, w)
            )
            btn.pack(side="left", fill="x", expand=True)

    # Deletes session files from disk. The assistant's RAG memory (self.memory)
    # lives separately, in the 'memory/' folder, and isn't touched here.
    def _delete_sessions(self, paths):
        deleted_active = False
        for path in paths:
            try:
                os.remove(path)
                if os.path.abspath(path) == os.path.abspath(self.current_session_path):
                    deleted_active = True
            except OSError as e:
                print(f"[!] Could not delete {path}: {e}")

        if deleted_active:
            # Without re-pointing, the next save of the active conversation would
            # recreate the very file the user just deleted.
            self._start_new_session_file()

    # Shows the full content of a saved session, read-only, with the option to
    # continue it as the active conversation.
    def _show_session(self, path, list_window):
        try:
            data, saved_summary, _ = self._read_session(path)
        except (OSError, json.JSONDecodeError) as e:
            messagebox.showerror("Error", f"Couldn't open that conversation:\n{e}")
            return

        window = ctk.CTkToplevel(self)
        window.title("Saved conversation")
        window.geometry("600x650")
        window.transient(self)

        text_box = ctk.CTkTextbox(window, state="normal", wrap="word", font=("Segoe UI", 13))
        text_box.pack(fill="both", expand=True, padx=10, pady=(10, 5))
        text_box.tag_config("user", foreground="#1f538d")
        text_box.tag_config("assistant_tag", foreground=self.COLOR_ASSISTANT)
        text_box.tag_config("summary", foreground="#8fce00")

        # If the conversation already has a summary of the old part, it's shown
        # at the top: it's what the assistant still remembers of that part.
        if saved_summary:
            text_box.insert("end", "📝 Summary of the earlier part:\n", "summary")
            text_box.insert("end", saved_summary + "\n\n", "summary")

        for message in data:
            role = message.get("role")
            content = message.get("content", "")
            if role == "user":
                text_box.insert("end", "You: ", "user")
                text_box.insert("end", content + "\n\n")
            elif role == "assistant":
                text_box.insert("end", f"{self.persona.name}: ", "assistant_tag")
                text_box.insert("end", content + "\n\n")
        text_box.configure(state="disabled")

        buttons_frame = ctk.CTkFrame(window, fg_color="transparent")
        buttons_frame.pack(fill="x", padx=10, pady=(0, 10))

        def continue_session():
            self._load_session(path)
            window.destroy()
            list_window.destroy()

        ctk.CTkButton(buttons_frame, text="▶️ Continue this conversation", command=continue_session).pack(side="left", padx=(0, 5))
        ctk.CTkButton(buttons_frame, text="Close", fg_color="#555555", command=window.destroy).pack(side="left")

    # Replaces the active conversation with a saved one, to keep talking from there
    def _load_session(self, path):
        try:
            data, saved_summary, saved_index = self._read_session(path)
        except (OSError, json.JSONDecodeError) as e:
            messagebox.showerror("Error", f"Couldn't load that conversation:\n{e}")
            return

        valid_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in data if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")
        ]
        if not valid_messages or valid_messages[0]["role"] != "system":
            valid_messages.insert(0, {"role": "system", "content": ""})

        # The summary travels with the conversation: otherwise, when reloading an
        # old chat the assistant would lose exactly the part that no longer fits.
        self.session_summary = saved_summary
        self._summarized_index = max(0, min(saved_index, len(valid_messages)))

        # Stop whatever is playing from the previous conversation before replacing it
        self.interrupt_generation()
        self._clear_audio_queue()

        self.history = valid_messages
        self.update_system_prompt()  # refresh the system prompt with the current instructions/language
        threading.Thread(target=self._warm_token_cache, daemon=True).start()

        # Keep writing to that session's file instead of creating a new one
        self.current_session_path = path

        self._render_history(self.history)
        self.clear_highlight()
        self.status_bar.configure(text="✅ Conversation loaded — you can continue where it left off", text_color="#8fce00")

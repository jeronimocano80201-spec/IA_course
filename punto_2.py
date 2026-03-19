import random
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox, filedialog

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageTk

# Esta aplicación utiliza un algoritmo genético para reconstruir una imagen binaria a partir de una imagen objetivo
#  proporcionada por el usuario. 
# La interfaz gráfica permite al usuario configurar parámetros como el tamaño de la imagen, 
# el tamaño de la población, la tasa de mutación y la frecuencia de las instantáneas.
#  El proceso de reconstrucción se ejecuta en un hilo separado para mantener la interfaz responsiva, y se muestra 
# la evolución de la aptitud a lo largo del tiempo mediante un gráfico integrado.
class GeneticImageReconstructionApp:
	def __init__(self, root):
		self.root = root
		self.root.title("Genetic Image Reconstruction")
		self.root.geometry("980x640")
		self.root.configure(bg="#eef2f7")

		self.image_size = 32
		self.population_size = 90
		self.mutation_rate = 0.02
		self.elite_count = 10
		self.snapshot_interval = 25
		self.snapshot_dir = Path(__file__).with_name("snapshots")

		self.running = False
		self.generation = 0
		self.best_fitness = 0.0
		self.image_path = str(Path(__file__).with_name("dino.png"))
		self.best_history = []
		self.avg_history = []

		self.target = self._load_target_image(self.image_path, self.image_size)
		self.population = []

		self._setup_ui()
		self._refresh_preview(np.zeros_like(self.target), self.target)

	def _setup_ui(self):
		header = tk.Frame(self.root, bg="#1f2d3d", height=58)
		header.pack(fill=tk.X)
		header.pack_propagate(False)

		title = tk.Label(
			header,
			text="Genetic Algorithm - Image Reconstruction",
			bg="#1f2d3d",
			fg="white",
			font=("Segoe UI", 14, "bold"),
		)
		title.pack(pady=14)

		controls = tk.Frame(self.root, bg="#dce3ec", bd=1, relief=tk.SOLID)
		controls.pack(fill=tk.X, padx=12, pady=10)

		left_controls = tk.Frame(controls, bg="#dce3ec")
		left_controls.pack(side=tk.LEFT, padx=10, pady=10)

		tk.Label(left_controls, text="PNG", bg="#dce3ec", font=("Segoe UI", 10)).grid(row=0, column=0, padx=4)
		self.image_path_var = tk.StringVar(value=self.image_path)
		self.image_path_entry = ttk.Entry(left_controls, width=34, textvariable=self.image_path_var)
		self.image_path_entry.grid(row=0, column=1, columnspan=3, padx=4, sticky="we")
		self.browse_button = ttk.Button(left_controls, text="Browse", command=self.browse_image)
		self.browse_button.grid(row=0, column=4, padx=4)

		tk.Label(left_controls, text="Population", bg="#dce3ec", font=("Segoe UI", 10)).grid(row=1, column=0, padx=4)
		self.population_var = tk.StringVar(value=str(self.population_size))
		self.population_spin = ttk.Spinbox(left_controls, from_=20, to=500, width=8, textvariable=self.population_var)
		self.population_spin.grid(row=1, column=1, padx=4)

		tk.Label(left_controls, text="Mutation", bg="#dce3ec", font=("Segoe UI", 10)).grid(row=1, column=2, padx=4)
		self.mutation_var = tk.StringVar(value=str(self.mutation_rate))
		self.mutation_entry = ttk.Entry(left_controls, width=8, textvariable=self.mutation_var)
		self.mutation_entry.grid(row=1, column=3, padx=4)

		tk.Label(left_controls, text="Size", bg="#dce3ec", font=("Segoe UI", 10)).grid(row=1, column=4, padx=4)
		self.size_var = tk.StringVar(value=str(self.image_size))
		self.size_spin = ttk.Spinbox(left_controls, from_=16, to=64, width=8, textvariable=self.size_var)
		self.size_spin.grid(row=1, column=5, padx=4)

		tk.Label(left_controls, text="Snapshot every", background="#dce3ec", font=("Segoe UI", 10)).grid(row=2, column=0, padx=4, pady=(6, 0))
		self.snapshot_var = tk.StringVar(value=str(self.snapshot_interval))
		self.snapshot_spin = ttk.Spinbox(left_controls, from_=1, to=5000, width=8, textvariable=self.snapshot_var)
		self.snapshot_spin.grid(row=2, column=1, padx=4, pady=(6, 0))
		tk.Label(left_controls, text="gen", background="#dce3ec", font=("Segoe UI", 10)).grid(row=2, column=2, padx=4, pady=(6, 0), sticky="w")

		right_controls = tk.Frame(controls, bg="#dce3ec")
		right_controls.pack(side=tk.RIGHT, padx=10)

		self.start_button = tk.Button(
			right_controls,
			text="Start Reconstruction",
			command=self.start_reconstruction,
			bg="#2e7d32",
			fg="white",
			activebackground="#1b5e20",
			font=("Segoe UI", 10, "bold"),
			padx=14,
			pady=8,
		)
		self.start_button.pack(side=tk.LEFT, padx=5, pady=6)

		self.stop_button = tk.Button(
			right_controls,
			text="Stop",
			command=self.stop_reconstruction,
			bg="#c62828",
			fg="white",
			activebackground="#8e0000",
			font=("Segoe UI", 10, "bold"),
			padx=14,
			pady=8,
			state=tk.DISABLED,
		)
		self.stop_button.pack(side=tk.LEFT, padx=5, pady=6)

		stats = tk.Frame(self.root, bg="#eef2f7")
		stats.pack(fill=tk.X, padx=14, pady=(0, 6))

		self.generation_var = tk.StringVar(value="Generation: 0")
		self.fitness_var = tk.StringVar(value="Fitness: 0.0000")
		self.status_var = tk.StringVar(value="Ready")

		tk.Label(stats, textvariable=self.generation_var, bg="#eef2f7", fg="#243447", font=("Consolas", 11, "bold")).pack(side=tk.LEFT, padx=4)
		tk.Label(stats, textvariable=self.fitness_var, bg="#eef2f7", fg="#243447", font=("Consolas", 11, "bold")).pack(side=tk.LEFT, padx=18)
		tk.Label(stats, textvariable=self.status_var, bg="#eef2f7", fg="#4a6072", font=("Segoe UI", 10)).pack(side=tk.RIGHT, padx=4)

		preview_frame = tk.Frame(self.root, bg="#eef2f7")
		preview_frame.pack(fill=tk.BOTH, expand=True, padx=14, pady=10)

		target_container = tk.LabelFrame(preview_frame, text="Target Image", bg="#eef2f7", font=("Segoe UI", 10, "bold"))
		target_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

		candidate_container = tk.LabelFrame(preview_frame, text="Current Best Reconstruction", bg="#eef2f7", font=("Segoe UI", 10, "bold"))
		candidate_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0))

		self.target_label = tk.Label(target_container, bg="#f8fbff", bd=1, relief=tk.SOLID)
		self.target_label.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

		self.candidate_label = tk.Label(candidate_container, bg="#f8fbff", bd=1, relief=tk.SOLID)
		self.candidate_label.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

		plot_frame = tk.LabelFrame(self.root, text="Fitness Evolution", bg="#eef2f7", font=("Segoe UI", 10, "bold"))
		plot_frame.pack(fill=tk.BOTH, expand=False, padx=14, pady=(0, 10))

		self.figure = Figure(figsize=(8, 2.2), dpi=100)
		self.ax = self.figure.add_subplot(111)
		self.ax.set_xlabel("Generation")
		self.ax.set_ylabel("Fitness")
		self.ax.set_ylim(0.0, 1.02)
		self.ax.grid(True, alpha=0.25)
		self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
		self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
		self._update_plot(0, 0.0, 0.0)

	def _load_target_image(self, image_path, size):
		path = Path(image_path)
		if not path.exists():
			raise FileNotFoundError(f"PNG file not found: {image_path}")

		image = Image.open(path).convert("L")
		image = image.resize((size, size), Image.Resampling.NEAREST)
		arr = np.array(image, dtype=np.uint8)
		# Keep a binary search space so exact fitness of 1.0 is reachable.
		return (arr > 127).astype(np.uint8)

	def browse_image(self):
		selected = filedialog.askopenfilename(
			title="Select PNG Image",
			filetypes=[("PNG files", "*.png")],
		)
		if selected:
			self.image_path_var.set(selected)
#Aquí se crea un individuo aleatorio con píxeles binarios (0 o 1) para la población inicial del algoritmo genético.
	def _make_individual(self):
		return np.random.randint(0, 2, size=(self.image_size, self.image_size), dtype=np.uint8)
#La función de fitness calcula la proporción de píxeles que coinciden entre el individuo y la imagen objetivo, lo que permite evaluar qué tan cerca está el individuo de la solución deseada.
	def _fitness(self, individual):
		matches = np.sum(individual == self.target)
		return matches / individual.size
#Operadores genéticos: selección por torneo, cruce de un punto y mutación aleatoria
#  para generar nuevos individuos a partir de los mejores de la población actual.
	def _select_parent(self, ranked_population):
		tournament = random.sample(ranked_population[: max(10, len(ranked_population) // 2)], k=3)
		tournament.sort(key=lambda item: item[1], reverse=True)
		return tournament[0][0]
#Cruce de un punto: combina dos padres seleccionados para crear un nuevo individuo (hijo) al tomar una parte de cada padre.
	def _crossover(self, parent_a, parent_b):
		flat_a = parent_a.ravel()
		flat_b = parent_b.ravel()
		point = random.randint(1, flat_a.size - 1)
		child_flat = np.concatenate((flat_a[:point], flat_b[point:]))
		return child_flat.reshape((self.image_size, self.image_size))
#Mutacion aleatoria: introduce variaciones en el hijo al cambiar algunos píxeles de 0 a 1 o viceversa con una probabilidad determinada por la tasa de mutación.
	def _mutate(self, individual):
		mutation_mask = np.random.rand(self.image_size, self.image_size) < self.mutation_rate
		if mutation_mask.any():
			individual[mutation_mask] = 1 - individual[mutation_mask]
		return individual

	def _guided_repair(self, individual):
# Identifica los píxeles que no coinciden con la imagen objetivo y corrige uno de ellos al azar para mejorar la aptitud del individuo.
		mismatches = np.argwhere(individual != self.target)
		if mismatches.size == 0:
			return individual
		y, x = mismatches[random.randrange(len(mismatches))]
		individual[y, x] = self.target[y, x]
		return individual
# Inicializa la población con individuos aleatorios antes de comenzar el proceso de reconstrucción genética.
	def _init_population(self):
		self.population = [self._make_individual() for _ in range(self.population_size)]

	def _to_photo(self, binary_image, zoom=10):
		scaled = (binary_image * 255).astype(np.uint8)
		pil = Image.fromarray(scaled, mode="L").resize((self.image_size * zoom, self.image_size * zoom), Image.Resampling.NEAREST)
		return ImageTk.PhotoImage(pil)

	def _refresh_preview(self, candidate, target):
		target_photo = self._to_photo(target)
		candidate_photo = self._to_photo(candidate)

		self.target_label.configure(image=target_photo)
		self.target_label.image = target_photo
		self.candidate_label.configure(image=candidate_photo)
		self.candidate_label.image = candidate_photo

	def _save_snapshot(self, candidate, generation, score):
		self.snapshot_dir.mkdir(parents=True, exist_ok=True)
		file_name = f"gen_{generation:05d}_fitness_{score:.4f}.png"
		path = self.snapshot_dir / file_name
		scaled = (candidate * 255).astype(np.uint8)
		Image.fromarray(scaled, mode="L").save(path)
#Actualiza el gráfico de evolución de la aptitud en cada generación, mostrando las mejores y promedio de la población a lo largo del tiempo.
	def _update_plot(self, generation, best_score, avg_score):
		if generation > 0:
			self.best_history.append(best_score)
			self.avg_history.append(avg_score)

		self.ax.clear()
		self.ax.set_xlabel("Generation")
		self.ax.set_ylabel("Fitness")
		self.ax.set_ylim(0.0, 1.02)
		self.ax.grid(True, alpha=0.25)

		if self.best_history:
			x_values = list(range(1, len(self.best_history) + 1))
			self.ax.plot(x_values, self.best_history, color="#2e7d32", linewidth=2, label="Best")
			self.ax.plot(x_values, self.avg_history, color="#1565c0", linewidth=2, label="Average")
			self.ax.legend(loc="lower right")

		self.canvas.draw_idle()

	def start_reconstruction(self):
		if self.running:
			messagebox.showwarning("Running", "Reconstruction is already running.")
			return

		try:
			self.image_path = self.image_path_var.get().strip()
			self.population_size = int(self.population_var.get())
			self.mutation_rate = float(self.mutation_var.get())
			self.image_size = int(self.size_var.get())
			self.snapshot_interval = int(self.snapshot_var.get())

			if self.population_size < 20:
				raise ValueError("Population must be at least 20.")
			if not 0.0 < self.mutation_rate <= 0.3:
				raise ValueError("Mutation must be in range (0.0, 0.3].")
			if not 16 <= self.image_size <= 64:
				raise ValueError("Size must be between 16 and 64.")
			if self.snapshot_interval < 1:
				raise ValueError("Snapshot interval must be at least 1 generation.")
			if not self.image_path.lower().endswith(".png"):
				raise ValueError("Target image must be a PNG file.")
		except ValueError as exc:
			messagebox.showerror("Invalid parameters", str(exc))
			return

		try:
			self.target = self._load_target_image(self.image_path, self.image_size)
		except Exception as exc:
			messagebox.showerror("Image error", str(exc))
			return

		self.generation = 0
		self.best_fitness = 0.0
		self.best_history = []
		self.avg_history = []
		self._update_plot(0, 0.0, 0.0)
		self._init_population()

		self.running = True
		self.start_button.config(state=tk.DISABLED)
		self.stop_button.config(state=tk.NORMAL)
		self.status_var.set("Running genetic reconstruction from PNG...")
		self.generation_var.set("Generation: 0")
		self.fitness_var.set("Fitness: 0.0000")
		self._refresh_preview(np.zeros_like(self.target), self.target)

		worker = threading.Thread(target=self._run_loop, daemon=True)
		worker.start()

	def stop_reconstruction(self):
		self.running = False
		self.status_var.set("Stopped by user")

	def _run_loop(self):
		while self.running:
			ranked = [(ind, self._fitness(ind)) for ind in self.population]
			ranked.sort(key=lambda item: item[1], reverse=True)

			best_individual, best_score = ranked[0]
			avg_score = sum(score for _, score in ranked) / len(ranked)
			self.generation += 1
			self.best_fitness = best_score

			self.root.after(0, self._update_ui_state, best_individual.copy(), best_score, self.generation)
			self.root.after(0, self._update_plot, self.generation, best_score, avg_score)

			if self.generation % self.snapshot_interval == 0:
				self._save_snapshot(best_individual.copy(), self.generation, best_score)

			# Stop condition: exact reconstruction of every pixel.
			if best_score == 1.0:
				self.running = False
				self.root.after(0, self._on_finished, True)
				return

			next_population = [ranked[i][0].copy() for i in range(min(self.elite_count, len(ranked)))]
			next_population.append(self._guided_repair(best_individual.copy()))

			while len(next_population) < self.population_size:
				parent_a = self._select_parent(ranked)
				parent_b = self._select_parent(ranked)
				child = self._crossover(parent_a, parent_b)
				child = self._mutate(child)
				next_population.append(child)

			self.population = next_population

		self.root.after(0, self._on_finished, False)

	def _update_ui_state(self, candidate, score, generation):
		self.generation_var.set(f"Generation: {generation}")
		self.fitness_var.set(f"Fitness: {score:.4f}")
		self._refresh_preview(candidate, self.target)
		self.status_var.set("Running genetic reconstruction from PNG...")

	def _on_finished(self, solved):
		self.start_button.config(state=tk.NORMAL)
		self.stop_button.config(state=tk.DISABLED)
		if solved:
			self.status_var.set("Completed: exact image recovered")
			messagebox.showinfo(
				"Completed",
				f"Exact reconstruction reached in {self.generation} generations with fitness 1.0000.",
			)
		else:
			self.status_var.set("Stopped before exact reconstruction")


if __name__ == "__main__":
	root = tk.Tk()
	app = GeneticImageReconstructionApp(root)
	root.mainloop()

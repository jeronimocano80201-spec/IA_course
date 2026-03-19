import tkinter as tk
from tkinter import ttk, messagebox
import threading
import random
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from statistics import mean, median, mode, stdev

#SE CREA EL PROCESADOR CON CARACTERÍSTICAS ALEATORIAS
def crear_procesador():
    return {
        "cores": random.randint(2, 32),
        "threads": random.randint(4, 64),
        "base_clock": round(random.uniform(2.0, 4.0), 2),
        "boost_clock": round(random.uniform(3.0, 5.5), 2),
        "cache": random.randint(4, 64),
        "tdp": random.randint(35, 150),
        "benchmark": random.randint(2000, 50000)
    }
#SE CALCULA LA APTITUD DE CADA PROCESADOR BASÁNDONOS EN SUS CARACTERÍSTICAS
def fitness(p):
    return (
        p["cores"] * 2 +
        p["threads"] * 1.5 +
        p["base_clock"] * 100 +
        p["boost_clock"] * 120 +
        p["cache"] * 5 +
        p["benchmark"] * 0.1 -
        p["tdp"] * 2        
    )
#SE REALIZA EL CRUCE ENTRE DOS PROCESADORES PARA CREAR UN HIJO CON CARACTERÍSTICAS DE AMBOS
def crossover(p1, p2):
    hijo = {}
    for key in p1:
        hijo[key] = random.choice([p1[key], p2[key]])
    return hijo
#SE REALIZA LA MUTACIÓN DE UN PROCESADOR CON UNA PROBABILIDAD DEL 10% PARA CADA CARACTERÍSTICA
def mutar(p):
    if random.random() < 0.1:
        p["cores"] = random.randint(2, 32)
    if random.random() < 0.1:
        p["tdp"] = random.randint(35, 150)
    return p

def calculate_statistics(fitness_values):
    """Calculate statistical measures from fitness values"""
    if not fitness_values:
        return {}
    
    sorted_values = sorted(fitness_values)
    stats = {
        "count": len(fitness_values),
        "minimum": min(fitness_values),
        "maximum": max(fitness_values),
        "mean": mean(fitness_values),
        "median": median(fitness_values),
        "dispersion": stdev(fitness_values) if len(fitness_values) > 1 else 0
    }
    
    try:
        stats["mode"] = mode(fitness_values)
    except:
        stats["mode"] = "N/A"  # No unique mode
    
    return stats

# GUI Application Class
class GeneticAlgorithmGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Genetic Algorithm - Processor Optimization")
        self.root.geometry("1200x800")
        self.root.config(bg="#f0f0f0")
        
        self.running = False
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.generation_count = 0
        self.top3_results = []
        self.current_statistics = {}
        
        self.setup_ui()
    
    def setup_ui(self):
        # Header Frame
        header_frame = tk.Frame(self.root, bg="#2c3e50", height=60)
        header_frame.pack(fill=tk.X, padx=0, pady=0)
        
        title_label = tk.Label(
            header_frame,
            text="Genetic Algorithm - Processor Optimization",
            font=("Arial", 18, "bold"),
            bg="#2c3e50",
            fg="white"
        )
        title_label.pack(pady=15)
        
        # Control Frame
        control_frame = tk.Frame(self.root, bg="#ecf0f1", relief=tk.RIDGE, bd=2)
        control_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Parameters
        params_frame = tk.LabelFrame(control_frame, text="Parameters", font=("Arial", 10, "bold"), bg="#ecf0f1")
        params_frame.pack(side=tk.LEFT, padx=10, pady=10, fill=tk.X, expand=True)
        
        tk.Label(params_frame, text="Generations:", bg="#ecf0f1", font=("Arial", 9)).pack(side=tk.LEFT, padx=5)
        self.generations_var = tk.StringVar(value="50")
        generations_spinbox = ttk.Spinbox(params_frame, from_=10, to=200, textvariable=self.generations_var, width=8)
        generations_spinbox.pack(side=tk.LEFT, padx=5)
        
        tk.Label(params_frame, text="Population Size:", bg="#ecf0f1", font=("Arial", 9)).pack(side=tk.LEFT, padx=5)
        self.population_var = tk.StringVar(value="200")
        population_spinbox = ttk.Spinbox(params_frame, from_=50, to=500, textvariable=self.population_var, width=8)
        population_spinbox.pack(side=tk.LEFT, padx=5)
        
        # Buttons
        button_frame = tk.Frame(control_frame, bg="#ecf0f1")
        button_frame.pack(side=tk.RIGHT, padx=10, pady=10)
        
        self.start_btn = tk.Button(
            button_frame,
            text="Start Algorithm",
            command=self.start_algorithm,
            bg="#27ae60",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=15,
            pady=8
        )
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = tk.Button(
            button_frame,
            text="Stop",
            command=self.stop_algorithm,
            bg="#e74c3c",
            fg="white",
            font=("Arial", 10, "bold"),
            padx=15,
            pady=8,
            state=tk.DISABLED
        )
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        # Main Content Frame (2 columns)
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left Column - Statistics and Results
        left_frame = tk.Frame(main_frame, bg="#f0f0f0")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # Statistics Frame
        stats_frame = tk.Frame(left_frame, bg="white", relief=tk.RIDGE, bd=2)
        stats_frame.pack(fill=tk.BOTH, expand=False, pady=(0, 5))
        
        stats_title = tk.Label(stats_frame, text="Population Statistics", font=("Arial", 11, "bold"), bg="white", fg="#2c3e50")
        stats_title.pack(pady=8)
        
        self.stats_text = tk.Text(stats_frame, height=8, width=50, font=("Courier", 9), wrap=tk.WORD)
        self.stats_text.pack(padx=10, pady=(0, 10), fill=tk.BOTH, expand=True)
        
        # Results Frame
        results_frame = tk.Frame(left_frame, bg="white", relief=tk.RIDGE, bd=2)
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        results_title = tk.Label(results_frame, text="Top 3 Results", font=("Arial", 11, "bold"), bg="white", fg="#2c3e50")
        results_title.pack(pady=8)
        
        self.results_text = tk.Text(results_frame, height=20, width=50, font=("Courier", 9), wrap=tk.WORD)
        self.results_text.pack(padx=10, pady=(0, 10), fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(results_frame, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=scrollbar.set)
        
        # Right Column - Chart
        right_frame = tk.Frame(main_frame, bg="white", relief=tk.RIDGE, bd=2)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        chart_title = tk.Label(right_frame, text="Fitness Evolution", font=("Arial", 11, "bold"), bg="white", fg="#2c3e50")
        chart_title.pack(pady=10)
        
        self.fig = Figure(figsize=(5, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("Generation")
        self.ax.set_ylabel("Fitness")
        self.ax.set_title("Best and Average Fitness Over Time")
        self.ax.grid(True, alpha=0.3)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Status Bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = tk.Label(self.root, textvariable=self.status_var, bg="#95a5a6", fg="white", font=("Arial", 9))
        status_bar.pack(fill=tk.X, padx=0, pady=0)
    
    def start_algorithm(self):
        if self.running:
            messagebox.showwarning("Warning", "Algorithm is already running!")
            return
        
        try:
            generations = int(self.generations_var.get())
            population_size = int(self.population_var.get())
            
            if generations < 10 or population_size < 50:
                messagebox.showerror("Error", "Generations must be >= 10 and Population Size >= 50")
                return
        except ValueError:
            messagebox.showerror("Error", "Please enter valid numbers!")
            return
        
        self.running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.results_text.delete("1.0", tk.END)
        self.stats_text.delete("1.0", tk.END)
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.generation_count = 0
        self.top3_results = []
        self.current_statistics = {}
        
        self.update_chart()
        
        thread = threading.Thread(target=self.run_algorithm, args=(generations, population_size))
        thread.daemon = True
        thread.start()
    #EL ALGORITMO GENÉTICO SE EJECUTA EN UN HILO SEPARADO PARA MANTENER LA INTERFAZ RESPONSIVA
    def run_algorithm(self, generations, population_size):
        try:
            #INICIA LA POBLACIÓN CON PROCESADORES ALEATORIOS
            poblacion = [crear_procesador() for _ in range(population_size)]
            
            for gen in range(generations):
                if not self.running:
                    break
                
                poblacion.sort(key=fitness, reverse=True)
                
                # Track fitness
                fitness_values = [fitness(p) for p in poblacion]
                best_fit = fitness_values[0]
                avg_fit = sum(fitness_values) / len(fitness_values)
                
                self.best_fitness_history.append(best_fit)
                self.avg_fitness_history.append(avg_fit)
                self.generation_count = gen + 1
                
                # Calculate statistics
                self.current_statistics = calculate_statistics(fitness_values)
                
                # Update UI
                self.status_var.set(f"Generation {gen + 1}/{generations} - Best Fitness: {best_fit:.2f}")
                self.display_statistics()
                self.root.update()
                self.update_chart()
                
                # Selection
                seleccionados = poblacion[:max(20, population_size // 10)]
                nueva_poblacion = seleccionados.copy()
                
                while len(nueva_poblacion) < population_size:
                    p1, p2 = random.sample(seleccionados, 2)
                    hijo = crossover(p1, p2)
                    hijo = mutar(hijo)
                    nueva_poblacion.append(hijo)
                
                poblacion = nueva_poblacion
            
            if self.running:
                poblacion.sort(key=fitness, reverse=True)
                self.top3_results = poblacion[:3]
                self.display_statistics()
                self.display_results()
                self.status_var.set(f"Algorithm completed! Best fitness: {fitness(self.top3_results[0]):.2f}")
        
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
            self.status_var.set("Error occurred")
        
        finally:
            self.running = False
            self.start_btn.config(state=tk.NORMAL)
            self.stop_btn.config(state=tk.DISABLED)
    
    def stop_algorithm(self):
        self.running = False
        self.status_var.set("Algorithm stopped by user")
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
    
    def display_results(self):
        self.results_text.delete("1.0", tk.END)
        
        for i, processor in enumerate(self.top3_results, 1):
            fit = fitness(processor)
            text = f"{'='*45}\n"
            text += f"TOP {i} - Fitness: {fit:.2f}\n"
            text += f"{'='*45}\n"
            text += f"Cores:        {processor['cores']}\n"
            text += f"Threads:      {processor['threads']}\n"
            text += f"Base Clock:   {processor['base_clock']} GHz\n"
            text += f"Boost Clock:  {processor['boost_clock']} GHz\n"
            text += f"Cache:        {processor['cache']} MB\n"
            text += f"TDP:          {processor['tdp']} W\n"
            text += f"Benchmark:    {processor['benchmark']}\n\n"
            
            self.results_text.insert(tk.END, text)
    
    def display_statistics(self):
        """Display population statistics"""
        self.stats_text.delete("1.0", tk.END)
        
        if not self.current_statistics:
            self.stats_text.insert(tk.END, "No statistics available")
            return
        
        stats = self.current_statistics
        
        text = "POPULATION STATISTICS\n"
        text += f"{'─'*43}\n\n"
        text += f"Count:        {stats['count']}\n"
        text += f"Minimum:      {stats['minimum']:.2f}\n"
        text += f"Maximum:      {stats['maximum']:.2f}\n"
        text += f"Mean:         {stats['mean']:.2f}\n"
        text += f"Median:       {stats['median']:.2f}\n"
        text += f"Mode:         {stats['mode'] if isinstance(stats['mode'], str) else f'{stats['mode']:.2f}'}\n"
        text += f"Std Dev:      {stats['dispersion']:.2f}\n"
        
        self.stats_text.insert(tk.END, text)
    
    def update_chart(self):
        self.ax.clear()
        
        if self.best_fitness_history:
            generations = range(1, len(self.best_fitness_history) + 1)
            self.ax.plot(generations, self.best_fitness_history, label="Best Fitness", color="#27ae60", linewidth=2, marker='o', markersize=3)
            self.ax.plot(generations, self.avg_fitness_history, label="Average Fitness", color="#3498db", linewidth=2, marker='s', markersize=3)
            self.ax.legend(loc='upper left')
            self.ax.grid(True, alpha=0.3)
        
        self.ax.set_xlabel("Generation")
        self.ax.set_ylabel("Fitness")
        self.ax.set_title("Best and Average Fitness Over Time")
        
        self.fig.tight_layout()
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = GeneticAlgorithmGUI(root)
    root.mainloop()

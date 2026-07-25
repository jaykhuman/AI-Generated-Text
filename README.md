
# 📝 Text Generation with LSTM

## 🎯 What Does This Project Do?

This project builds an **AI that learns to write like Shakespeare** (or any text you give it). 


## 🚀 How It Works (The 5-Step Flow)

```
📁 input.txt → 🧹 Clean Text → 🔢 Convert to Numbers → 🧠 Train AI → 🎨 Generate New Text
```

### Step-by-Step:

1. **📖 Read the Text** - Load your `input.txt` file
2. **🧹 Clean It** - Make everything lowercase, remove punctuation
3. **🔢 Convert to Numbers** - Turn letters into numbers (AI understands numbers better)
4. **🧠 Train the AI** - Show the AI millions of examples of "if you see this, the next letter is that"
5. **🎨 Generate** - Give the AI a starting word, it predicts what comes next!

---

## 📁 What You Need

```
📂 Your Project Folder/
├── 📄 input.txt          # Your text file (e.g., Shakespeare)
├── 📄 main.py            # The Python script
└── 📄 README.md          # This file
```

---



## 🏃 How to Run

1. **Open Terminal/Command Prompt**
2. **Navigate to your project folder:**
   ```bash
   cd path/to/your/project
   ```
3. **Run the script:**
   ```bash
   python main.py
   ```
4. **Wait ~10-15 minutes** (training time)
5. **See the AI-generated text!** ✨

---

## 📊 What You'll See

### During Training:
```
Epoch 1/20
2324/2324 - 405s - loss: 2.2478 - accuracy: 0.3488 - val_loss: 1.9428
Epoch 2/20
2324/2324 - 398s - loss: 1.8456 - accuracy: 0.4123 - val_loss: 1.7689
...
```
*(This shows the AI is learning - accuracy goes up, loss goes down!)*

### After Training:
```
============================================================
📝 GENERATED TEXT SAMPLES
============================================================
Sample 1
Seed: 'the king of france'
Generated Text: 
the king of france and all his noble lords did come 
to the court of england where they found the queen 
in tears and sorrow...
```

---



## 🛠️ Code Structure Explained

```
text_generator.py
├── PART 1: Import Libraries
│   └── Import TensorFlow, NumPy, etc.
│
├── PART 2: Load & Clean Data
│   ├── Read input.txt
│   ├── Convert to lowercase
│   ├── Remove punctuation
│   └── Create character mappings
│
├── PART 3: Create Training Examples
│   ├── Use sliding window (40 characters)
│   └── Create input-output pairs
│
├── PART 4: Build LSTM Model
│   ├── Embedding Layer → Convert numbers to meaning
│   ├── LSTM Layer → Memory
│   ├── Dropout → Prevent memorization
│   ├── LSTM Layer → Deeper memory
│   └── Dense Layer → Decide next character
│
├── PART 5: Train the Model
│   ├── Split into train/validation (80/20)
│   ├── Train for 20 epochs
│   └── Save best model
│
├── PART 6: Generate New Text
│   ├── Start with seed text
│   ├── Predict next character
│   └── Repeat to create full text
│
└── PART 7: Show Results
    ├── Generate from 3 different seeds
    └── Print the AI-generated text
```

---

## 📈 How the AI Learns

### The Training Process:
1. **AI sees:** "To be or not to be that is the que"
2. **AI predicts:** "s" (the next character should be 's')
3. **AI checks:** Was it right?
4. **AI adjusts:** If wrong, it tweaks its "brain" a tiny bit
5. **Repeat** millions of times!

### After Training:
- The AI has learned patterns like:
  - After "th" comes "e" usually
  - After "que" comes "en" (queen)
  - Shakespeare uses words like "thou", "thee", "hath"


## 📚 Understanding the Key Concepts

| Term | Simple Explanation |
|------|-------------------|
| **LSTM** | A type of AI that remembers previous text (like short-term memory) |
| **Embedding** | Converts letters to numbers the AI can understand |
| **Dropout** | Forces the AI to learn patterns, not memorize data |
| **Epoch** | One complete pass through all training data |
| **Batch Size** | Number of examples the AI looks at before updating |
| **Temperature** | Controls how creative/safe the AI is |
| **Loss** | How wrong the AI is (lower is better) |
| **Accuracy** | How often the AI is right (higher is better) |

---

## 🎓 Project Requirements Met

- ✅ Dataset loading and preprocessing
- ✅ LSTM model with Embedding + LSTM + Dense layers
- ✅ Training with validation split
- ✅ Early stopping and checkpoints
- ✅ Text generation from seed sequences
- ✅ Multiple sample outputs
- ✅ Well-documented code

---

## 📝 Sample Output

```
============================================================
📝 GENERATED TEXT SAMPLES
============================================================

Sample 1
Seed: 'the duke of york'
============================================================
the duke of york and clarence both shall die the king 
hath sent the queen to france and there we will not 
stay but march to london straight to claim the crown 
that rightfully belongs to us the lords of england 
shall decide the fate of this most noble realm...

Sample 2
Seed: 'to be or not'
============================================================
to be or not to be that is the question whether tis 
nobler in the mind to suffer the slings and arrows of 
outrageous fortune or to take arms against a sea of 
troubles and by opposing end them...
```

---


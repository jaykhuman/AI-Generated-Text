

# ============================================
# PART 1: IMPORT LIBRARIES
# ============================================
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import string  # For removing punctuation
import time  # To track training time

print("=" * 60)
print("TEXT GENERATION WITH LSTM")
print("=" * 60)


# PART 2: DATASET LOADING AND PREPROCESSING


print("\nSTEP 1: Loading dataset...")

# 1. Load the text dataset
with open('input.txt', 'r', encoding='utf-8') as file:
    text = file.read()
print(f"   ✅ Loaded {len(text):,} characters")

MAX_CHARS = 50000  # Change to 100000 for better quality
if len(text) > MAX_CHARS:
    text = text[:MAX_CHARS]
    print(f" Trimmed to first {MAX_CHARS:,} characters (for faster training)")

# 2. Convert to lowercase
print("  Converting to lowercase...")
text = text.lower()

# 3. Remove punctuation
print(" Removing punctuation...")
text = text.translate(str.maketrans('', '', string.punctuation))
# Also remove extra spaces
text = ' '.join(text.split())

print(f" Text cleaned: {len(text):,} characters remaining")

# 4. Tokenize into characters
print(" Creating character mappings...")
chars = sorted(list(set(text)))
char_to_num = {char: i for i, char in enumerate(chars)}
num_to_char = {i: char for i, char in enumerate(chars)}
print(f" Found {len(chars)} unique characters")

# 5. Convert text to numbers
text_numbers = [char_to_num[char] for char in text]



# PART 3: CREATE INPUT-OUTPUT PAIRS

print("\n📝 STEP 2: Creating training sequences...")


sequence_length = 40  # How many characters to look at
step = 3  # Slide window by 3 characters

# Create input-output pairs
inputs = []  # Input sequences
outputs = []  # Next character (output)

for i in range(0, len(text_numbers) - sequence_length, step):
    # Input: sequence of tokens
    inputs.append(text_numbers[i:i + sequence_length])
    # Output: next token in sequence
    outputs.append(text_numbers[i + sequence_length])

# Convert to numpy arrays
X = np.array(inputs)
y = np.array(outputs)

print(f" Created {len(X):,} training examples")

# ============================================
# PART 4: MODEL DESIGN (PDF requirement)
# ============================================

print("\n STEP 3: Building LSTM model...")

# Build the model
model = Sequential([
    # Embedding layer
    Embedding(len(chars), 128, input_length=sequence_length),

    # First LSTM layer
    LSTM(128, return_sequences=True),

    # Dropout for regularization
    Dropout(0.2),

    # Second LSTM layer
    LSTM(128),

    # Dropout again
    Dropout(0.2),

    # Dense output layer with softmax
    Dense(len(chars), activation='softmax')
])

# Compile with suitable loss and optimizer
model.compile(
    loss='sparse_categorical_crossentropy',  # Suitable loss function
    optimizer='adam',  # Adam optimizer
    metrics=['accuracy']
)

# Display model architecture
model.summary()

# PART 5: MODEL TRAINING (PDF requirement)


print("\nSTEP 4: Training model...")

# Split into training and validation
# Using 80% training, 20% validation
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]
print(f"   Training samples: {len(X_train):,}")
print(f"   Validation samples: {len(X_val):,}")

# Early stopping to prevent overfitting
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,  # Stop if no improvement for 5 epochs
    restore_best_weights=True,
    verbose=1
)

# Checkpoints to save best model
checkpoint = ModelCheckpoint(
    'best_model.keras',  # Using .keras format
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=20,  # 🔥 REDUCED from 50 to 20 for faster training
    batch_size=256,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, checkpoint],
    verbose=1
)



# PART 6: TEXT GENERATION

print("\n STEP 5: Generating new text...")


def generate_text(seed_text, length=300, temperature=0.8):

    generated = seed_text
    current = seed_text.lower()

    for _ in range(length):
        # Get the last 'sequence_length' characters
        current_numbers = []
        for char in current[-sequence_length:]:
            if char in char_to_num:
                current_numbers.append(char_to_num[char])
            else:
                current_numbers.append(0)  # Unknown character

        # Pad if needed
        while len(current_numbers) < sequence_length:
            current_numbers.insert(0, 0)

        # Predict next character
        prediction = model.predict(np.array([current_numbers]), verbose=0)[0]

        # Apply temperature
        prediction = prediction ** (1 / temperature)
        prediction = prediction / prediction.sum()

        # Choose next character based on predictions
        next_char_index = np.random.choice(len(chars), p=prediction)
        next_char = num_to_char[next_char_index]

        # Add to generated text
        generated += next_char
        current += next_char

    return generated


# PART 7: GENERATED TEXT OUTPUT (PDF requirement)


print("\n" + "=" * 60)
print("GENERATED TEXT SAMPLES")
print("=" * 60)

# Get seed sequences from dataset
words = text.split()

# Multiple different seeds
seeds = [
    ' '.join(words[:5]),  # First 5 words
    ' '.join(words[50:55]),  # Words from position 50
    ' '.join(words[100:105])  # Words from position 100
]

# Generate text for each seed
for i, seed in enumerate(seeds, 1):
    print(f"\n{'=' * 60}")
    print(f"Sample {i}")
    print(f"Seed: '{seed}'")
    print(f"{'=' * 60}")

    generated = generate_text(seed, length=300, temperature=0.8)
    print(generated)
    print()

print("\n" + "=" * 60)
print(" All done! Check the generated text above.")
print("=" * 60)


# PART 8: SAVE MODELS

print("\n Saving models...")

# Save the final model
model.save('text_generator_final.keras')
print(" Model saved as 'text_generator_final.keras'")
print(" Best model saved as 'best_model.keras'")

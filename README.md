   <h2 align='center'> 
Work in Progress 
</h2>

This is a backend for [klonos](https://github.com/zendrix396/klonos)

# Chess Engine

* Establish the Search Tree
* Neural Net to ***prune*** the Search Tree
## Definition: Value Network
V = f(State)

**What is V?**
* V = -1 Black wins board state
* V = 0 draw board state
* V = 1 White wins board state
## Converting Board State to Vector

**State(Board):**

Pieces (2+7*2=16)
* Universal
    * Blank
    * Blank (En Passant)
* Pieces
    * Pawn
    * Bishop
    * Knight
    * Rook
    * Rook (can castle)
    * Queen
    * King

Extra State:
* which one to move

> **8x8x4+1 = 257 bits (vectors of 0 or 1)**


### Bellman Equation
>Value(Current State) = Immediate_Reward + Value(Next_state)
### MiniMax
>Calculating the next best possible move considering the opponent has also selected the it's best possible move
##
### Basic concept of Deep Learning
3 Main Components
* Activation functions (Relu, tanh)
* Layers 
* Optimizers (Adam)

### Web Interface
* Play vs computer or watch AI play itself
* Drag and drop pieces on the board

### Training
* Train on PGN files from chess databases
* Convolutional neural network for board evaluation
* Alpha-beta pruning with beam search

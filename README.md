# Grokking Deep Learning

Study notes on the foundations of deep learning, from forward propagation and gradient descent to CNNs, language models, and recurrent neural networks.

## C1: Why learn deep learning?

- notes
    - Deep learning has the **potential for significant automation** of **skilled labor**
        - Low cost alternative for call center, taxi drivers, low level business analyst.
        - This book is more about what's inside the framework than learning the framework itself.
        - Frameworks: Torch, TensorFlow, Keras, Jupyter Notebook, NumPy, Anaconda
        - Tip: Anytime we encounter a math concept, use an alternative analogy for what the formula is actually doing.
        *Everything should be made as simple as possible, but not simpler.*

## C2: Fundamental Concepts

- notes
    - **What is ML?**
        - Field of study and **development of machines** that can learn **without** being **explicitly programmed.**
    - **How does machine learn?**
        - In essence, machine **observe** a pattern and **attempt to imitate** it either **directly** or **indirectly**.
        ML ~= Monkey see - Monkey do
    - **What is deep learning?**
        - Deep learning is the **subset of methods in ML**, primarily using **artificial neural networks**. Essentially, ANN is the **building blocks of Deep Learning**
        - **Artificial neural networks** is a "**class of algorithm**" loosely inspired by human brain.
        - Deep learning uses **neural networks** to perform both supervised and unsupervised **prediction**
    - **What deep learning is used for?**
        - **Image**: Image recognition
        - **Text**: Natural language processing (NLP)
        - **Audio**: Automatic speech recognition
    - **What is supervised ML?**
        - The **direct imitation** of a pattern between two datasets.
        - Use one dataset (input) to predict the other (output)
            - **Input**: What you know?  ⇒  **Output**: What you want to know?
            - **Image**: Using the **pixels** of an image to **detect** the presence or absence of a cat
            - **Audio**: Using a **raw audio** file to **predict a transcript** of the audio
            - **Text**:
                - Using someone’s **words** to predict whether they’re happy or sad
                - Using the movies you’ve liked to **predict** more movies you may like
    - **What is un-supervised ML?**
        - Mostly transforms **one** dataset into **multiple** datasets - **clustering**.
        - Serves to “find patterns in this data”.
            - Example: Customer segmentation based on spend data.
    - **What is parametric vs non-parametric models ?**
        
        
        |   **Parametric** | **Non-Parametric** |
        | --- | --- |
        |  Fixed number of models | Infinite. Based on data iself |
        | Trial-Error approach | Counting and probability  |
        | *Eg: Child trying to fit shape into hole does it random trial and error* | *Adult counts sides of shape to figure out the corresponding hole* |
    - **What is deep learning paradigm?**
        - Predict, compare and learn

## **C3: Neural Prediction - Forward propagation**

- notes
    - **What does neural network do?**
        - Accepts an input - **Information**
        - Accepts the weights - **Knowledge**
        - Delivers the output - **Prediction**
            
            ![NN](resources/nn.png)
            
    - **Prediction with Single Input ⇒ Single output**
        - Simplest form of neural network.
        - Leverages the power of multiplication.
        - Multiply the input by weight. “Scale” the input by certain amount.
    
    ![Untitled](resources/nn_simple.png)
    
    - **Prediction with Single Input ⇒ Multiple output**
        - Vector **element wise** multiplication
        
        ![Untitled](resources/nn_one_many.png)
        
    - **Prediction with Multiple Input ⇒ Single output**
        - **Dot product.**  Weighted sum of 2 vectors.
            
            ![Untitled](resources/many-one.png)
            
    - **Prediction with Multiple Input ⇒ Multiple output**
        - **Independent dot product** for each input.
        - **Vector matrix** multiplication.
        
        ![Untitled](resources/many_many.png)
        
    - **What are the basic or fundamental math concepts within neural network?**
        - **Vector** - list of numbers
        - **Matrix** - list of vectors.
        - **Dot product** - **Weighted sum** of two vectors.
        - Loosely stated, a **dot product** gives you a ***notion of similarity*** between two vectors.
        - **Properties** of dot product
        
        ```python
        input = [ 0, 1, 0, 1]
        weights = [ 1, 0, 1, 0]
        partialWeights = [0.5, 0, 0.5, 0]
        negativeWeights = [-1, 0, -1, 0]
        ```
        
        - **Logical AND** of each element of input and weight
        - **Partial** ANDing is a bonus and is exploited when modeling **probabilities** in neural networks
        - **Negative** value of a element in weight can be considered as NOT operation.
        - **Matrix** - list of vectors.
        - **Matrix vector multiplication** is the **dot product** of every row in the matrix
        - The columns of the left matrix must equal the rows on the right, such that **(a,b).dot(b,c) = (a,c)**
        
        ![Untitled](resources/dot_product.png)
        
    - **What is forward propagation?**
        - Neural network takes input and makes prediction is called **forward propagation.**
        - Activations are numbers in the network that are not weights
        - The **activations** are **propagated** forward in the neural network.
        - It’s called forward propagation because data flows forward through the network—from inputs to outputs—propagating activations layer by layer.
        
        ![image.png](resources/image.png)
        
    - **Summary**
    
    | Input | Weights | Prediction | Math |
    | --- | --- | --- | --- |
    | 1 | 1 | 1 | Multiplication |
    | 1 | V | V | Element wise multiple of weights with input |
    | V | V | 1 | Weighted sum (a.k.a dot product) |
    | V | M | V | Matrix multiplication of weighted sum. |

## **C4: Neural Learning - Gradient Descent**

- notes
    - Entire chapter is about prediction with **single** input.
    - **Why do we compare ?**
        - Compare gives a **measurement**  of how much a prediction“missed” by (a.k.a error).
        - **Error** - the diff between actual and desired(or expected) prediction
        - **Compare** and **learn** help adjusts the **weights f**or **accurate** prediction
        - Typically leverage **mean squared error** so bigger errors are amplified and smaller errors are diminished further.
        
        ```python
        error = (desired_prediction - actual_prediction) ** 2
        ```
        
    - **What does learn mean?**
        - Learning is adjusting the weight to reduce the error to 0.
        - The learning process is about **error attribution**, the art of figuring out how **each weight** played its part in creating error.
        - Learning in **ANNs** is a search problem: you’re searching for the best possible configuration of weights so the network’s **error** falls as closer to 0 as possible.
        - Best error attribution for deep learning is **Gradient Descent**
    - **What is hot and cold learning?**
        - Simplest form of learning.
        - Wiggle around the weight to accurate prediction.
        - In-efficient - 3 predictions at time
        - **Good with direction** but not so with amount.
        - **Step-amount** is **arbitrary**
            - **Not based on input or weight**. So corrections can be low for big errors or high for small errors.
            - Can sometimes lead to never complete prediction.
    - **Is there a better alternative to hot/cold learning?**
        - **Understand relationship** of all variables involved
        - Universal truth - formula for neural network with learning.
        
        ```python
        **error** =. (desired_prediction - (input * **weight**)) ** 2
        ```
        
        - Fine tuning above..
            - **desired_prediction** is a constant. It is the goal we like to achieve.
            - **input** is a constant. you don’t change input to reach desired goal. This is loosely how *inceptionism* works.
            - So for given input to desired prediction, we need to understand the relation ship between **error** and **weight**.
    - **What is derivative?**
        - Consider a question of “When u turn a screw driver how much does the screw move?” Formally this is called **derivative**.
        - **Derivative** is how one variable affects or move the other variable in a function.
        
        ![image.png](resources/image%201.png)
        
        - **Derivative as slope**
            - When you plot the two variables of function in a graph, the **slope** at a point in the line or curve is same as the **derivate**.
            - **Slope** provides the **direction**. The **steepness** gives the **amount**.
            - We can now use this graph to determine both **direction** and **amount t**o reduce the error for a weight.
    - **What is gradient descent?**
        - Gradient means **slope**
        - Descent means move **downwards**.
    
    ![Untitled](resources/gradient_descent.png)
    
    - **Gradient descent for learning**
        - **Finding error minimums**.  Using gradient descent we can now reduce the error to minimum.
        - Applying the derivative concept, we can now calculate **both amount and direction** in one step to reduce the error.
            - **delta** = (desired_prediction - actual_prediction) - ***a.k.a pure error***
            - **weighted_delta** = delta * input. This is the **derivate** for error and weight
                - To fix a mistake, figure out how much each weight contributed to that mistake.
            - Key properties of Gradient descent
                - Pure error (**Delta**) - positive/negative - raw direction and amount missed.
                - **Scaling (Weighted Delta)** - correction amount **relative to input** - bigger or smaller.
                - **Stopping** - No correction required - like when input is zero.
        - Divergence is when the network overcorrects. Happens when input is large.
        - Alpha is to prevent weight updates overcorrecting.
        - Too small alpha will cause learning to be slow. Too big will not prevent overcorrecting.
        - Finding right alpha is more art then science.

## **C5:   Generalizing Gradient Descent**

- notes
    1. Single Input ⇒ Single output
        1. **predict. actual_prediction** = neural_network(input, weight)
        2. **calculate delta. delta** = (desired_prediction - actual_prediction)
        3. **calculate weight delta**. weighted_delta = delta * input
        4. **adjust weight**.  **weight** += weighted_delta
    2. Multiple input ⇒ Single output
        1. **predict. actual_prediction** = **weighted_sum**(input, weight).
        2. same as above 1. 
        
        ![Untitled](resources/nn_many_one.png)
        
    3. Single input ⇒ Multiple output
        1. **predict**. actual_prediction **= element_wise_multiple(**input,weights**)**
        2. **calculate delta of each output.**  delta**[i]** = desired_prediction[i] - actual_prediction[i]
        3. **calculate weight delta of each output**. weighted_delta[i] = delta[i] * input
        4. adjust weight for each **output.** weights**[i]** += weighted_delta[i]
    4. Multiple input ⇒ Multiple output
        1. **predict. actual_prediction = matrix_multiplication(**inputs,weights**)**
        2. **calculate delta of each output.** 
        3. **calculate weight delta of each input as there are multiple inputs**
        4. adjust weight  **of each input as there are multiple inputs**
        
    

## **C6:   First NN with introduction to backward propagation**

- notes
    - Learning **finds co-relation** between **two** datasets
        - A key part of why neural networks learn is *error attribution*, which means given a **shared error**, the network needs to figure out which weights **contributed** (so they can be adjusted) and which weights **did *not*** contribute (so they can be left alone).
        - L*earning rewards correlation* with larger weights.
    - The prediction (output) is a **weighted** sum of the **inputs**. The learning algorithm **rewards** inputs that **correlate** with the output with **upward** pressure (toward 1) on their weight while **penalizing** inputs with **discorrelation** with **downward** pressure. The weighted sum of the inputs find perfect correlation between the input and the output by weighting decorrelated inputs to 0.
    - **Overfitting.**  Sometime when a particular configuration of weights *accidentally* creates perfect correlation between the prediction and the output dataset (such that error == 0) without giving the heaviest weight to the best inputs, *the neural network **will stop learning***. The greatest challenge you’ll face with deep learning is convincing your neural network to <u>***generalize**</u>* instead of just ***memorize***.
    - **No co-relation**: Sometimes, co-relation can conflicts itself such that is really no direct co-relation between input and output.
        - Adjusting the weights to reduce the error over a series of training examples ultimately searches for correlation between the input and the output layers. If no correlation exists, then the error will never reach 0.
        - Because the input dataset doesn’t correlate with the output dataset, you’ll use the input dataset to create an **intermediate dataset** that *does* have correlation with the output. It’s kind of like cheating.
    - **Stacking neural networks**
        - Introduce the **intermediate dataset** so there is co-relation with output even when there is none with input.
        - In multi-layer network, how do we calculate the delta of the intermediate layer/s.
            - Solution is to use the **delta** of the **last** layer (say layer 3) and **multiply** by the **weight** associated with nodes of the **previous** layer (layer 2). It is opposite of prediction.
            - This process of **moving delta signal** around is called **backward propagation**
            - All back propagation lets you do is say, “Hey, if you want this node to be x amount higher, then each of these previous four nodes needs to be x*weights_1_2 amount higher/lower, because these weights were amplifying the prediction by weights_1_2 times.”
        - Key problem with stacking network is that a**nything that the three-layer network can do, the two-layer network can also do.** For any two consecutive weighted sums of the input, there exists a single weighted sum with exactly identical behavior.
            - 1 * 0.25 * 0.9 = 0.225. and 1 * 0.225 = 0.225 **are same.**
            - Solution to this problem is to **conditionally** (sometimes) **co-relate** in middle layers when stacking. In the example of street light, by turning off any middle node whenever it would be negative, you allow the network to sometimes subscribe to correlation from various inputs. This is impossible for two-layer neural networks, thus adding power to three-layer nets.
            - The tweak here is that the network is now **non-linear.** One best non-linear is <u>**relu**</u>.
            - Relu - **Re**ctified **L**inear **U**nit, where the function returns value only when it is positive. Otherwords, “if the node would be negative, set it to 0”.
            
            **

## **C7:   Simple visualization of Neural network**

- notes
    - inputs = lo
    - l1 = relu(loWo)
    - l2 = l1*W1
    - **l2 = relu(loWo)W1**
    
    ![Untitled](resources/nn_layers.png)
    

## **C8:   Overfitting and solution**

- notes
    - Neural network that **overfits** is a neural network that has
    learned the ***noise*** in the dataset **instead** of making decisions based only on the ***true signal***
    - **Regularization** is a subset of methods used to **encourage generalization** in learned models, often by **increasing** the **difficulty** for a model to learn the fine-grained details of training data.
    - Simplest regularization is **early stopping**.
        - Run the model against second dataset - **validation set**
        - Detect and stop as soon as accuracy on validation drops.
    - Industry standard regularization: **Dropout**
        - During training, randomly set neurons to 0
        - Dropout makes a **big network** act like a **little one** by randomly training little subsections of the network at a time, and little networks don’t overfit.
        - Small network is more like coarse-grained mud while large network is like fine grained. So large network can capture fine grained details easily than small network.
        - So to make large network resistant to fine grained details, the ****drop out turns large network to small network during training.
        - Dropout makes it more difficult for the network to train on the training data. It’s like running a marathon with weights on your legs. It’s harder to train, but when you take off the weights for the big race, you end up running quite a bit faster because you trained for something that was much more difficult.
    - **Ensembling** works
        - Due to random at the start of NN, no two neural networks learn the same way.
        - Although it’s likely that large, un-regularized neural networks will overfit to noise, it’s unlikely they will **overfit** to the ***same* noise**.
        - Neural networks, even though they’re randomly generated, still start by learning the **biggest**, most **broadly sweeping features** before learning much about the noise.
        - So two neural network will often learn **different** mistakes, but always learn the **same signal.**

## **C9:   Activation functions**

- notes
    - An activation function is a function applied to the neurons in a layer during prediction.
    - Characteristics of good activation function
        - Non-Linear
        - Derivates should be efficient for computation
        - Continuous
        - Does not change direction
    - Hidden layer funcs
        - sigmoid: 0 - 1
        - tanh: -1 to 1
        - relu: 0 for - ve, 1 for + ve
    - Final layer funcs
        - no func
        - softmax: It encourages the network to predict one output with very high probability.
        - sigmoid

## **C10:   CNN**

### notes

- “Convolution” means sliding a small pattern over an input and measuring how well they match, and CNNs are named after this operation because it is their fundamental building block.
- CNNs learn exactly the **same way** as any neural network. The only difference is

what the weights represent

- In a normal NN → weights connect neurons
- In a CNN → weights form **filters**
- **Filters** with shared weights let CNNs learn a **pattern once** and reuse it everywhere, whereas traditional neural networks must relearn the same pattern for every position.
    - NN: memorizing pixel addresses
    - CNN: The filter learns **general patterns,** Not location-specific noise
- **Pooling** is a non-learnable layer that summarizes local feature activations so the network focuses on presence rather than exact position.
- Before training starts, the human chooses the architecture:
    - Filter size (e.g., 3×3, 5×5)
    - Number of filters (e.g., 32, 64)
    - Number of layers
    - Stride, padding
    - Pooling or not
- CNNs are:
    - Faster
    - Cheaper
    - Easier to deploy
    - Better on edge devices
- CNNs are still **dominant**:
    - Vision pipelines
    - Medical scans
    - OCR
    - Robotics
    - Edge AI

## **C11:   NN for natural language**

- notes
    - Text needs to be converted to numbers for Neural network
    - Understanding neurons….
        - Neurons on the hidden layers represent a grouping.
        - The words with **similar weights** (0_1) will end up with similar group of neurons in hidden layers
        - Words ending up in **similar neurons in hidden layer** will then have similar prediction (output) due to weights (1_2)
        - Abstractly, in terms of neural networks, **a neuron has similar meaning** to other neurons in the same layer if and only if it has similar weights connecting it to the next and/or previous layers.
        - Meaning of neuron is entirely based on the target labels being predicted. Everything in the neural network is contexualized based on the correlation summarization trying to correctly make predictions.
    - Choice of **loss function** determines neural network knowledge
        - In this chapter, the input (movie review) and the number of layers were the same between the two exercises - movie review prediction & fill blanks. However neural network learned two different things because the output of the loss function was different
            - fill blanks - predict next word
            - movie review - predict positve/negative
    - Linear Compression of Property in Word Embeddings - Word analogies
        - In simpler terms, the idea is that certain linguistic properties (such as gender, tense, analogy, or similarity) can be captured and manipulated by simple mathematical operations like addition or subtraction in the space where word embeddings reside.
            - **Word Embeddings:**
            Word embeddings are a way to represent words as vectors in a continuous, high-dimensional space (e.g., 100-300 dimensions). These vectors are learned based on the context in which words appear in large text corpora and are designed so that semantically similar words are closer to each other in this space.
            - **Linear Relationships:**
            The key insight of word embeddings is that many semantic relationships between words can be represented as **linear relationships** in the vector space. For example, certain properties of words—such as gender or plurality—can be represented by simple **linear shifts** in the vector space.
            - Assuming there are 2 dimensions - Gender/Royality
                - Word King - man = Queen - woman
                - In hidden layers there will be grouping for each of these dimension as neural network learns using the loss function.
                - King will subscribe to Royal and Male, Queen will subscribe to Royal and female.

## **C12:   RNN for natural language**

### General notes

- Key challenge for NN is in handling **sequences** of words/sentences.
- One neuron for each word in sentence and repeat this operation for every word.
    - They work by having connections that allow information to be passed from one step of the sequence to the next, giving them a form of "memory" of previous inputs.
    - The weights are cumulative for all the words in the sentence. Leading to **exploding** or **vanishing** gradients. One solution - start the weights with identity matrix.
- Problems with RNN
    - Using one gradient (recurrent - in the lab exercise) for all words in the sequence can lead to  exploding (large) or vanishing (too small) gradient.
    - Supports only a **short term memory** - just the preceding neuron in the sequence.
- Key application areas included:
    - **Natural Language Processing (NLP):**
        - **Machine Translation:** Google Translate famously used LSTM-based sequence-to-sequence models before switching to the Transformer.
        - **Language Modeling & Text Generation:** Predicting the next word or generating coherent text/poetry.
        - **Sentiment Analysis and Named Entity Recognition (NER):** Analyzing sequential text data to classify sentiment or tag entities (like people, organizations, or locations).
    - **Time Series Data:**
        - **Forecasting:** Predicting stock prices, weather patterns, or energy demand by analyzing historical data sequences.
    - **Bioinformatics:** Modeling DNA or protein sequences for applications like drug discovery.
    - **Recommendation Systems:** Predicting a user's next action (like the next video to watch on YouTube or product to buy on an e-commerce site) based on their sequence of past interactions.
- Other resources for Recurrent Neural Network
    - https://www.youtube.com/watch?v=UNmqTiOnRfg
    - [https://www.youtube.com/watch?v=AsNTP8Kwu80](https://www.youtube.com/watch?v=AsNTP8Kwu80)
    
    [https://www.youtube.com/watch?v=dqoEU9Ac3ek](https://www.youtube.com/watch?v=dqoEU9Ac3ek)
    

### Why Transformers Dominate?

- **Parallelization:** Transformers process the entire sequence **simultaneously** using the self-attention mechanism, which is much faster and more efficient on modern GPU hardware than the step-by-step sequential processing of RNNs.
- **Long-Range Dependencies:** The self-attention mechanism allows the model to look at *any* two words in a sequence simultaneously, regardless of how far apart they are. This effectively solves the **vanishing gradient problem** that plagued traditional RNNs, enabling Transformers to better capture long-range context.
- **Scalability:** Their efficiency allows them to be trained on massive datasets, leading to the creation of today's largest and most capable LLMs.

## **C13:   Introduction to NN framework**

- 

## **C14:   LSTM**

- 

6-6:30 PM:  Refresh on all chapters from 1-8
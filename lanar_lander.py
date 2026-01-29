# %%
import time
from collections import deque, namedtuple
import random

import gymnasium as gym
import numpy as np
import PIL.Image
import tensorflow as tf
import keras

from pyvirtualdisplay.display import Display

# %%
# virtual display to render lunar lander
Display(size=(840, 840)).start()

# %%
# create environment
env = gym.make("LunarLander-v3", render_mode="rgb_array")
# reset environment
observation, info = env.reset()

# %%
# render environment and take a step to get the frame
frame = env.render()
PIL.Image.fromarray(frame) # type: ignore

# %%
# to create dqn later on
state_size = env.observation_space.shape
# num_actions has to be an int for keras to accept it
num_actions = int(env.action_space.n)  # type: ignore

print(f"{state_size=}\n{num_actions=}")

# %%
action = 0 # do nothing

# run a single time step with the action
observation, reward, terminated, truncated, done = env.step(action)

current_state = observation

# %%
# create q network
q_network = keras.Sequential([
    keras.layers.Input(state_size),
    keras.layers.Dense(units=64, activation="relu"),
    keras.layers.Dense(units=64, activation="relu"),
    keras.layers.Dense(units=num_actions, activation="linear")
])

"""Target Network
If we update our q-model with its current guess, the model will oscillate and/or diverge 
massively every time it learns something new. Therefore we will create a target network
to make a stable target which will get updated only every C cycles (instead of every cycle)"""
# create target Q^-Network
target_q_network = keras.Sequential([
    keras.layers.Input(state_size),
    keras.layers.Dense(units=64, activation="relu"),
    keras.layers.Dense(units=64, activation="relu"),
    keras.layers.Dense(units=num_actions, activation="linear")
])

ALPHA = 1e-3
optimizer = keras.optimizers.Adam(learning_rate=ALPHA)

# %%
"""Experience Replay
If the agent learns sequentially, it will forget what it learned originally because it only 
knows its recent actions. Therefore we will store its passed experiences to occasionally 
"remind" the agent what it learned previously."""
# named tuple to store experiences
Experience = namedtuple(
    "Experience", field_names=["state", "action", "reward", "next_state", "done"])

# %%
def compute_loss(
    experiences: tuple, 
    gamma:float, 
    q_network:keras.Sequential, 
    target_q_network:keras.Sequential
) -> tf.Tensor:
    """Calculates the loss using mse.

    Args:
        experiences (tuple): tuple of ["state", "action", "reward", "next_state", "done"]
        gamma (float): The discount factor.
        q_network (keras.Sequential): Keras model for predicting the q_values
        target_q_network (keras.Sequential): Keras model for predicting the targets
    
    Returns:
      loss: (TensorFlow Tensor(shape=(0,), dtype=int32)) the Mean-Squared Error between
            the y targets and the Q(s,a) values.
    """
    # unpack mini-batch of experience tuples
    states, actions, rewards, next_states, done_vals = experiences
    
    # compute max Q^(s, a); 
    # this will have shape of batch size (ie. max reward for each experience)
    max_qsa = tf.reduce_max(target_q_network(next_states), axis=-1)
    
    # set y to R if done, else y = R + γ max Q^(s,a)
    y_targets = ((rewards + gamma * max_qsa) * (1 - done_vals)) + (done_vals * rewards)
    # y_targets = rewards + (gamma * max_qsa * (1 - done_vals))
    
    # get q values of all possible actions. shape=(batch_size, num_actions)
    q_values = q_network(states)
    
    # get indices of q_values based on the actions taken
    indices = tf.stack([tf.range(q_values.shape[0]), tf.cast(actions, tf.int32)], axis=1)
    
    # q_values of actions taken shape=(batch_size,)
    y_pred = tf.gather_nd(q_values, indices)
    
    # Compute loss
    # Loss = (Target_Q - q_values_of_actions_taken)**2
    loss = keras.losses.mean_squared_error(y_true=y_targets, y_pred=y_pred)
    
    return loss #type: ignore

# %%
def get_actions_non_vectorized(q_values: np.ndarray, epsilon: float):
    """gets the actions with the highest reward with 1 - epsilon probability and random with
    epsilon probability

    Args:
        q_values (np.ndarray): values returned from the Q-network; shape:(batch_size, num_actions)
        epsilon (float): probability to randomly choose actions
    
    Returns:
        actions (np.ndarray): action to take per batch, shape=(batch_size)
    """
    num_actions = q_values.shape[1]
    
    actions = []
    for row in q_values:
        # with probability 1 - epsilon take best action
        if np.random.random() > epsilon:
            action = np.argmax(row)
        # with probability epsilon take random action
        else:
            action = np.random.choice(num_actions)
        actions.append(action)
    return np.array(actions)

def get_actions(q_values: np.ndarray, epsilon: float) -> np.ndarray:
    """gets the actions with the highest reward with 1 - epsilon probability and random with
    epsilon probability

    Args:
        q_values (np.ndarray): values returned from the Q-network; shape:(batch_size, num_actions)
        epsilon (float): probability to randomly choose actions
        
    Returns:
        actions (np.ndarray): action to take per batch, shape=(batch_size)
    """
    rng = np.random.default_rng()
    
    batch_size, _ = q_values.shape
    
    # get array of bools with probability epsilon to be true; shape=(batch_size,)
    random_bools = (np.random.random(size=batch_size) < epsilon).astype(int)
    
    r_actions = rng.choice(random_bools, axis=1) * random_bools

    best_actions = np.argmax(q_values, axis=1) * (1 - random_bools)
    
    return np.where(random_bools == 1, r_actions, best_actions)

# %%
def get_action(q_values: tf.Tensor, epsilon: float = 0.0) -> int:
    """Returns an action using an ε-greedy policy.

    Args:
        q_values (tf.Tensor): 
            The Q values returned by the Q-Network.
            this TensorFlow Tensor should have a shape of [1, num_actions] and its elements should
            have dtype=tf.float32.
        epsilon (float, optional): The current value of epsilon.. Defaults to 0.0.

    Returns:
        An action (int).
    """
    # convert tensor to a numpy array safely (works for eager tensors and numpy arrays)
    q_values = np.asarray(q_values)[0]
    # with probability 1 - epsilon take best action
    if np.random.random() > epsilon:
        return int(np.argmax(q_values))
    # with probability epsilon take random action
    return int(np.random.choice(len(q_values)))
    

# %%
BATCH_SIZE = 64
def check_update_conditions(current_timestep: int, num_steps_upd: int, 
                            memory_buffer: deque[Experience], batch_size:int=BATCH_SIZE) -> bool:
    """checks if current_timestep is a multiple of num_steps_upd and memory_buffer contains
    at least batch_size experiences

    Args:
        current_timestep (int): current timestep in environment
        num_steps_upd (int): number of steps to update the target q-network
        memory_buffer (deque[Experience]): deque of experiences
        batch_size (int, optional): batch size that will be used to train the network. 
        Defaults to BATCH_SIZE.

    Returns:
        bool: if target q-network should be updated
    """
    # add 1 to current_timestep because it is zero indexed
    if (current_timestep + 1) % num_steps_upd == 0 and len(memory_buffer) > batch_size:
        return True
    return False

# %%
def get_experiences(memory_buffer:deque[Experience], batch_size:int=BATCH_SIZE
                    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """samples a batch size of experiences from memory_buffer at random, 
    converts them to tf.Tensors, and then returns them as a tuple

    Args:
        memory_buffer (deque[Experience]): a deque containing experiences to sample from
        batch_size (int, optional): number of experiences to return. Defaults to BATCH_SIZE.

    Returns:
        tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]: 
        tuple of (states, actions, rewards, next_states, done_vals) as tf.Tensors
    """
    experiences = random.sample(memory_buffer, k=batch_size)
    # Extract fields from experiences using getattr
    states = tf.convert_to_tensor(
        np.array([e.state for e in experiences if e is not None]), dtype=tf.float32)
    actions = tf.convert_to_tensor(
        np.array([e.action for e in experiences if e is not None]), dtype=tf.float32)
    rewards = tf.convert_to_tensor(
        np.array([e.reward for e in experiences if e is not None]), dtype=tf.float32)
    next_states = tf.convert_to_tensor(
        np.array([e.next_state for e in experiences if e is not None]), dtype=tf.float32)
    done_vals = tf.convert_to_tensor(
        np.array([e.done for e in experiences if e is not None]).astype(np.uint8), 
        dtype=tf.float32)
    
    return (states, actions, rewards, next_states, done_vals) 

# %%
def update_target_network(q_network: keras.Sequential, target_q_network: keras.Sequential):
    """
    Updates the weights of the target Q-Network using a soft update.
    
    The weights of the target_q_network are updated using the soft update rule:
    
                    w_target = (TAU * w) + (1 - TAU) * w_target
    
    where w_target are the weights of the target_q_network, TAU is the soft update
    parameter, and w are the weights of the q_network.
    
    Args:
        q_network (keras.Sequential): 
            The Q-Network. 
        target_q_network (keras.Sequential):
            The Target Q-Network.
    """
    tau = 1e-3 # soft update parameter
    
    for target_weights, q_network_weights in zip(
        target_q_network.weights, q_network.weights
    ):
        target_weights.assign(tau * q_network_weights + (1.0 - tau) * target_weights)

# %%
@tf.function
def agent_learn(experiences: Experience, gamma: float):
    """
    Updates the weights of the Q networks.
    
    Args:
      experiences: (tuple) tuple of ["state", "action", "reward", "next_state", "done"] namedtuples
      gamma: (float) The discount factor.
    
    """
    # calculate loss
    with tf.GradientTape() as tape:
        loss = compute_loss(experiences, gamma, q_network, target_q_network)
    
    # get gradients of the loss with respect to weights
    gradients = tape.gradient(loss, q_network.trainable_weights)
    
    # update weights of q-network 
    optimizer.apply_gradients(zip(gradients, q_network.trainable_variables)) # type: ignore
    
    # update weights of target network
    update_target_network(q_network, target_q_network)
        

# %%
E_DECAY = 0.995  # ε-decay rate for the ε-greedy policy.
E_MIN = 0.01  # Minimum ε value for the ε-greedy policy.
def get_new_epsilon(current_epsilon: float) -> float:
    """Updates the epsilon value for the ε-greedy policy.

    Args:
        current_epsilon (float): current epsilon value

    Returns:
        float: new epsilon value
    """
    return max(E_MIN, current_epsilon * E_DECAY)

# %%
start = time.time()

num_episodes = 2_000
max_num_timestamps = 1_000

total_point_history = []

num_p_av = 100    # number of total points to use for averaging
epsilon = 1.0     # initial ε value for ε-greedy policy (this will decrease)

# create memory buffer
MEMORY_SIZE = 100_000
memory_buffer = deque(maxlen=MEMORY_SIZE)

# set target q-network weights to policy q-network weights
target_q_network.set_weights(q_network.get_weights())

# perform TODO
for i in range(num_episodes):
    # reset the environment to the initial state at every new episode
    state, info = env.reset()
    total_points = 0
    
    for t in range(max_num_timestamps):
        
        # From the current state S choose an action A using an ε-greedy policy
        state_qn = np.expand_dims(state, axis=0) # expand dims for tf
        q_values = q_network(state_qn)
        action = get_action(q_values, epsilon)
        
        # take action and receive reward + next_state
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated  # Ensure `done` is a boolean value
        
        # store experience in memory buffer
        memory_buffer.append(Experience(state, action, reward, next_state, done))
        
        # update 
        NUM_STEPS_FOR_UPDATE = 4
        update = check_update_conditions(t, NUM_STEPS_FOR_UPDATE, memory_buffer)
        
        if update:
            # sample random mini-batch of experience
            experiences = get_experiences(memory_buffer)
            
            GAMMA = 0.995
            agent_learn(experiences, GAMMA)
        
        state = next_state.copy()
        total_points += float(reward)
        
        if done:
            break
    total_point_history.append(total_points)
    av_latest_points = np.mean(total_point_history[-num_p_av:])
    
    # update epsilon
    epsilon = get_new_epsilon(epsilon)
    
    print(f"\rEpisode {i+1} | Total point average of the last {num_p_av} episodes: {av_latest_points:.2f}", end="")

    if (i+1) % num_p_av == 0:
        print(f"\rEpisode {i+1} | Total point average of the last {num_p_av} episodes: {av_latest_points:.2f}")

    # We will consider that the environment is solved if we get an
    # average of 200 points in the last 100 episodes.
    if av_latest_points >= 200.0:
        print(f"\n\nEnvironment solved in {i+1} episodes!")
        q_network.save('lunar_lander_model.keras')
        break
        
tot_time = time.time() - start

print(f"\nTotal Runtime: {tot_time:.2f} seconds ({(tot_time/60):.2f} min)")
            

# %%
# taken from machine learning specialization by andrew ng on coursera
from IPython.display import display, display_html
import imageio
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import base64
import numpy as np
def plot_history(point_history, **kwargs):
    """
    Plots the total number of points received by the agent after each episode together
    with the moving average (rolling mean). 

    Args:
        point_history (list):
            A list containing the total number of points the agent received after each
            episode.
        **kwargs: optional
            window_size (int):
                Size of the window used to calculate the moving average (rolling mean).
                This integer determines the fixed number of data points used for each
                window. The default window size is set to 10% of the total number of
                data points in point_history, i.e. if point_history has 200 data points
                the default window size will be 20.
            lower_limit (int):
                The lower limit of the x-axis in data coordinates. Default value is 0.
            upper_limit (int):
                The upper limit of the x-axis in data coordinates. Default value is
                len(point_history).
            plot_rolling_mean_only (bool):
                If True, only plots the moving average (rolling mean) without the point
                history. Default value is False.
            plot_data_only (bool):
                If True, only plots the point history without the moving average.
                Default value is False.
    """

    lower_limit = 0
    upper_limit = len(point_history)

    window_size = (upper_limit * 10) // 100

    plot_rolling_mean_only = False
    plot_data_only = False

    if kwargs:
        if "window_size" in kwargs:
            window_size = kwargs["window_size"]

        if "lower_limit" in kwargs:
            lower_limit = kwargs["lower_limit"]

        if "upper_limit" in kwargs:
            upper_limit = kwargs["upper_limit"]

        if "plot_rolling_mean_only" in kwargs:
            plot_rolling_mean_only = kwargs["plot_rolling_mean_only"]

        if "plot_data_only" in kwargs:
            plot_data_only = kwargs["plot_data_only"]

    points = point_history[lower_limit:upper_limit]

    # Generate x-axis for plotting.
    episode_num = [x for x in range(lower_limit, upper_limit)]

    # Use Pandas to calculate the rolling mean (moving average).
    rolling_mean = pd.DataFrame(points).rolling(window_size).mean()

    plt.figure(figsize=(10, 7), facecolor="white")

    if plot_data_only:
        plt.plot(episode_num, points, linewidth=1, color="cyan")
    elif plot_rolling_mean_only:
        plt.plot(episode_num, rolling_mean, linewidth=2, color="magenta")
    else:
        plt.plot(episode_num, points, linewidth=1, color="cyan")
        plt.plot(episode_num, rolling_mean, linewidth=2, color="magenta")

    text_color = "black"

    ax = plt.gca()
    ax.set_facecolor("black")
    plt.grid()
    plt.xlabel("Episode", color=text_color, fontsize=30)
    plt.ylabel("Total Points", color=text_color, fontsize=30)
    yNumFmt = mticker.StrMethodFormatter("{x:,}")
    ax.yaxis.set_major_formatter(yNumFmt)
    ax.tick_params(axis="x", colors=text_color)
    ax.tick_params(axis="y", colors=text_color)
    plt.show()


def display_table(current_state, action, next_state, reward, done):
    """
    Displays a table containing the current state, action, next state, reward, and done
    values from Gym's Lunar Lander environment.

    All floating point numbers in the table are displayed rounded to 3 decimal places
    and actions are displayed using their labels instead of their numerical value (i.e
    if action = 0, the action will be printed as "Do nothing" instead of "0").

    Args:
        current_state (numpy.ndarray):
            The current state vector returned by the Lunar Lander environment 
            before an action is taken
        action (int):
            The action taken by the agent. In the Lunar Lander environment, actions are
            represented by integers in the closed interval [0,3] corresponding to:
                - Do nothing = 0
                - Fire right engine = 1
                - Fire main engine = 2
                - Fire left engine = 3
        next_state (numpy.ndarray):
            The state vector returned by the Lunar Lander environment after the agent
            takes an action, i.e the observation returned after running a single time
            step of the environment's dynamics using env.step(action).
        reward (numpy.float64):
            The reward returned by the Lunar Lander environment after the agent takes an
            action, i.e the reward returned after running a single time step of the
            environment's dynamics using env.step(action).
        done (bool):
            The done value returned by the Lunar Lander environment after the agent
            takes an action, i.e the done value returned after running a single time
            step of the environment's dynamics using env.step(action).
    
    Returns:
        table (Pandas Dataframe):
            A dataframe containing the current_state, action, next_state, reward,
            and done values. This will result in the table being displayed in the
            Jupyter Notebook.
    """
    
    STATE_VECTOR_COL_NAME = 'State Vector'
    DERIVED_COL_NAME = 'Derived from the State Vector (the closer to zero, the better)'
    
    # States
    add_derived_info = lambda state: np.hstack([
        state, 
        [(state[0]**2 + state[1]**2)**.5],
        [(state[2]**2 + state[3]**2)**.5],
        [np.abs(state[4])]
    ])
    
    modified_current_state = add_derived_info(current_state)
    modified_next_state = add_derived_info(next_state)
    
    states = np.vstack([
        modified_current_state, 
        modified_next_state,
        modified_next_state - modified_current_state,        
    ]).T
    
    get_state = lambda idx, type=np.float32: dict(zip(
        ['Current State', 'Next State'], 
        states[idx].astype(type)
    ))

    # Actions
    action_labels = [
        "Do nothing",
        "Fire right engine",
        "Fire main engine",
        "Fire left engine",
    ]

    display(
        pd.DataFrame({
            ('', '', ''): {'Action': action_labels[action], 'Reward': reward, 'Episode Terminated': done},
            (STATE_VECTOR_COL_NAME, 'Coordinate', 'X (Horizontal)'): get_state(0),
            (STATE_VECTOR_COL_NAME, 'Coordinate', 'Y (Vertical)'): get_state(1),
            (STATE_VECTOR_COL_NAME, 'Velocity', 'X (Horizontal)'): get_state(2),
            (STATE_VECTOR_COL_NAME, 'Velocity', 'Y (Vertical)'): get_state(3),
            (STATE_VECTOR_COL_NAME, 'Tilting', 'Angle'): get_state(4),
            (STATE_VECTOR_COL_NAME, 'Tilting', 'Angular Velocity'): get_state(5),
            (STATE_VECTOR_COL_NAME, 'Ground contact', 'Left Leg?'): get_state(6, np.bool),
            (STATE_VECTOR_COL_NAME, 'Ground contact', 'Right Leg?'): get_state(7, np.bool),
            (DERIVED_COL_NAME, 'Distance from landing pad', ''): get_state(8),
            (DERIVED_COL_NAME, 'Velocity', ''): get_state(9),
            (DERIVED_COL_NAME, 'Tilting Angle (absolute value)', ''): get_state(10),
        })\
            .fillna('')\
            .reindex(['Current State', 'Action', 'Next State', 'Reward', 'Episode Terminated'])\
            .style\
            .applymap(lambda x: 'background-color : grey' if x == '' else '')\
            .set_table_styles(
                [
                    {"selector": "th", "props": [("border", "1px solid grey"), ('text-align', 'center')]},
                    {"selector": "tbody td", "props": [("border", "1px solid grey"), ('text-align', 'center')]},
                ]
            )
    )
    
def embed_mp4(filename):
    """
    Embeds an MP4 video file in a Jupyter notebook.
    
    Args:
        filename (string):
            The path to the the MP4 video file that will be embedded (i.e.
            "./videos/lunar_lander.mp4").
    
    Returns:
        Returns a display object from the given video file. This will result in the
        video being displayed in the Jupyter Notebook.
    """

    video = open(filename, "rb").read()
    b64 = base64.b64encode(video)
    tag = """
    <video width="840" height="480" controls>
    <source src="data:video/mp4;base64,{0}" type="video/mp4">
    Your browser does not support the video tag.
    </video>""".format(
        b64.decode()
    )

    display_html(tag)

def create_video(filename, env: gym.Env, q_network, fps=165):
    """
    Creates a video of an agent interacting with a Gym environment.

    The agent will interact with the given env environment using the q_network to map
    states to Q values and using a greedy policy to choose its actions (i.e it will
    choose the actions that yield the maximum Q values).
    
    The video will be saved to a file with the given filename. The video format must be
    specified in the filename by providing a file extension (.mp4, .gif, etc..). If you 
    want to embed the video in a Jupyter notebook using the embed_mp4 function, then the
    video must be saved as an MP4 file. 
    
    Args:
        filename (string):
            The path to the file to which the video will be saved. The video format will
            be selected based on the filename. Therefore, the video format must be
            specified in the filename by providing a file extension (i.e.
            "./videos/lunar_lander.mp4"). To see a list of supported formats see the
            imageio documentation: https://imageio.readthedocs.io/en/v2.8.0/formats.html
        env (Gym Environment): 
            The Gym environment the agent will interact with.
        q_network (tf.keras.Sequential):
            A TensorFlow Keras Sequential model that maps states to Q values.
        fps (int):
            The number of frames per second. Specifies the frame rate of the output
            video. The default frame rate is 30 frames per second.  
    """

    frames = []
    done = False
    state = env.reset()[0]
    frame = env.render()
    frames.append(np.array(frame))
    while not done:
        state = np.expand_dims(state, axis=0)
        q_values = q_network(state)
        action = np.argmax(q_values.numpy()[0])
        state, reward, terminated, truncated, _  = env.step(action)
        done = terminated or truncated
        frame = env.render()
        frames.append(np.array(frame))
    
    imageio.mimsave(filename, frames, fps=fps)
    return reward

# %%
plot_history(total_point_history)

# %%
# Suppress warnings from imageio
import logging
logging.getLogger().setLevel(logging.ERROR)

# %%
filename = "./videos/lunar_lander.mp4"
reward = create_video(filename, env, q_network)
embed_mp4(filename)
reward

# %%
# Load your saved model
loaded_model = keras.models.load_model('lunar_lander_model.keras')

# Create environment (re-create to be safe)
# env = gym.make("LunarLander-v3", render_mode="human") # 'human' lets you see it live

state, info = env.reset()
done = False
total_reward = 0

print("Starting inference...")

while not done:
    # 1. Preprocess state exactly as in training
    state_qn = np.expand_dims(state, axis=0)
    
    # 2. Predict Q-values
    q_values = loaded_model(state_qn)
    
    # 3. PURE GREEDY STRATEGY (No Epsilon)
    # Simply take the index of the highest Q-value
    action = np.argmax(q_values[0])
    
    # 4. Step
    state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    total_reward += reward

print(f"Final Score: {total_reward:.2f}")
env.close()



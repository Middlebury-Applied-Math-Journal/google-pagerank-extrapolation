# Extrapolation Method on Google's PageRank Algorithm

PageRank is an algorithm developed by Google to determine the importance of webpage and help organize the results that show up in response to a random user's input.
 Since real world web graphs contain an enormous amount of pages and links, computing this eigenvector directly using eigenvalue solvers would br computationally expensive. 
 For the Power Method, when the ratio approaches one, the convergence becomes slow, resulting in the need for a large number of matrix-vector products.
 This project investigates the use of the Aitken acceleration technique to improve the convergence of the Power method when computing PageRank.
 This study will examine the number of iterations and the matrix-vector products required to reach the specified accuracy, as well as how the dampening parameter and web structure influence convergence.
 This thesis will also explore the mathematical principals behind the Aitken acceleration technique, including how extrapolation can reduce the influence of slowly decaying error components in an iterative process.
## File Structure

- `README.md` — this file
- `pdf/` — location of the final PDF paper
- `bio/` — location of bio information and image
- `MATLAB/` — folder holding MATLAB files
    - `functions/` — location of code recreating all results in paper
    - `results/` — location of exported figures
    - `src/` — location of function files
    - `validation/` — location of code validating core algorithm

## MATLAB Software Instructions

The MATLAB files exp1_image_reconstruction under experiments and validate_solvers under validation both require the MATLAB package, Image Processing Toolbox, to run image reconstructions. 

## Attribution and AI Disclosure statement

# AI tool usage

Code: Used Claude as a learning aid to explore implementation alternatives.
Figures: Used Claude to transform hand-drawn diagrams into Tikz diagrams and fix colors 
Article: Used Claude to identify grammatical issues in prose. 

# Existing Repositories and Code Resources

[Randomized-Kaczmarz-Algorithm](https://github.com/LeeeeeLy/Randomized-Kaczmarz-Algorithm/tree/main): Adapted the framework of 'kaczmarz.m' to construct 'myKaczmarz' by modifying the row indexing, stopping criteria, and preprocessing.
	

//! Fits a line to noisy data and prints the loss as it falls.
//!
//! Run with `cargo run -p linear --example fit_a_line`.

use linear::{descend, line, LinearModel, TrainConfig};

fn main() {
    let dataset = line(50, 3.0, 2.0, 0.1, 7);
    let (model, history) = descend(LinearModel::zero(), &dataset, TrainConfig::new(0.1, 300));

    println!("step 0: loss {:.6}", history.first_loss());
    for (step, &loss) in history.losses().iter().enumerate().skip(1).step_by(50) {
        println!("step {step}: loss {loss:.6}");
    }
    println!();
    println!("weight  {:.4}  (true 3.0)", model.weight());
    println!("bias    {:.4}  (true 2.0)", model.bias());
}

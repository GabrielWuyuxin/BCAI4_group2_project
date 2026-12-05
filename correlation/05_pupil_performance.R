# Reproduce the corresponding participant-centered report panel.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "within_person.R"))
run_correlation("05_pupil_performance", "pupil_exploration", "performance", "Exploration pupil size", "Next-screen performance", "-0.4094", "0.296", TRUE)

# ISyE 562 — Sports Group 2
# PGA Tour Cut Prediction Shiny application
# This version automatically creates the model/data on first launch.
# No .rds files need to be moved from the analysis notebook.
# It uses the same data URLs, features, date split, and tuned decision-tree
# method as the team's revised R Markdown analysis.

library(shiny)
library(dplyr)
library(tidymodels)
library(rpart)

# Compatibility for older UI calls
small <- shiny::tags$small
library(readr)
library(tidyr)

# ----- One-time automatic setup -----
# The first launch requires internet access to fetch the 2025 CSVs.
# The fitted model and datasets are cached here for offline reuse later.
needed_files <- c("final_fit.rds", "pga_master.rds", "course_data.rds")

load_source_csv <- function(local_name, url) {
  if (file.exists(local_name)) {
    return(readr::read_csv(local_name, show_col_types = FALSE))
  }
  message("Downloading: ", local_name)
  result <- tryCatch(
    readr::read_csv(url, show_col_types = FALSE),
    error = function(e) {
      stop(
        "Unable to download ", local_name, ". Check your internet connection. ",
        "Original error: ", conditionMessage(e), call. = FALSE
      )
    }
  )
  readr::write_csv(result, local_name)
  result
}

# Returns the mean of prior FIVE tournament appearances, excluding the current
# tournament. At least 3 nonmissing SG observations are required per category.
prior_avg <- function(x, n = 5) {
  vapply(seq_along(x), function(i) {
    if (i == 1) return(NA_real_)
    previous <- x[seq.int(max(1, i - n), i - 1)]
    if (sum(!is.na(previous)) < 3) return(NA_real_)
    mean(previous, na.rm = TRUE)
  }, numeric(1))
}

if (all(file.exists(needed_files))) {
  message("Loading cached PGA model and datasets.")
  final_fit <- readRDS("final_fit.rds")
  pga_master <- readRDS("pga_master.rds")
  course_data <- readRDS("course_data.rds")
} else {
  # These URLs come directly from the team's PGA analysis notebook.
  course_data <- load_source_csv(
    "course_data.csv",
    "https://raw.githubusercontent.com/wkessler-oss/PGA-Tour-ML-Analysis/main/Course%20Data.csv"
  )
  pga_master <- load_source_csv(
    "PGA_2025_Master.csv",
    "https://raw.githubusercontent.com/wkessler-oss/PGA-Tour-ML-Analysis/main/PGA_2025_Master.csv"
  )

  required_master <- c("player", "start_date", "tournament_name", "course_name",
                       "finish_pos", "sg_ott", "sg_app", "sg_arg", "sg_putt")
  if (!all(required_master %in% names(pga_master))) {
    stop("Source data is missing a required field: ",
         paste(setdiff(required_master, names(pga_master)), collapse = ", "))
  }
  if (!all(c("course", "adj_driving_distance") %in% names(course_data))) {
    stop("Course data is missing course or adj_driving_distance.")
  }

  pga_master <- pga_master %>%
    mutate(
      start_date = as.Date(start_date),
      cut_status = case_when(
        finish_pos == "CUT" ~ "Missed Cut",
        finish_pos %in% c("W/D", "WD", "DQ", "MDF") ~ NA_character_,
        is.na(finish_pos) ~ NA_character_,
        TRUE ~ "Made Cut"
      )
    ) %>%
    arrange(player, start_date, tournament_name) %>%
    group_by(player) %>%
    mutate(
      prior_sg_ott = prior_avg(sg_ott),
      prior_sg_app = prior_avg(sg_app),
      prior_sg_arg = prior_avg(sg_arg),
      prior_sg_putt = prior_avg(sg_putt)
    ) %>%
    ungroup()

  course_data <- course_data %>%
    mutate(adj_driving_distance = as.numeric(adj_driving_distance))

  model_data <- pga_master %>%
    inner_join(course_data, by = c("course_name" = "course")) %>%
    select(start_date, tournament_name, cut_status, prior_sg_ott,
           prior_sg_app, prior_sg_arg, prior_sg_putt,
           adj_driving_distance) %>%
    tidyr::drop_na() %>%
    mutate(cut_status = factor(cut_status,
                               levels = c("Made Cut", "Missed Cut"))) %>%
    arrange(start_date, tournament_name)

  dates <- sort(unique(model_data$start_date))
  if (length(dates) < 6) stop("Too few tournament dates to train the model.")
  cutoff_date <- dates[floor(0.80 * length(dates))]
  train_data <- model_data %>% filter(start_date <= cutoff_date)

  tree_recipe <- recipe(
    cut_status ~ prior_sg_ott + prior_sg_app + prior_sg_arg +
      prior_sg_putt + adj_driving_distance,
    data = train_data
  )
  tune_spec <- decision_tree(
    cost_complexity = tune(), tree_depth = tune(), min_n = tune()
  ) %>%
    set_engine("rpart") %>%
    set_mode("classification")

  tune_wf <- workflow() %>%
    add_recipe(tree_recipe) %>%
    add_model(tune_spec)

  message("Training the same tuned decision tree as the revised PGA notebook.")
  set.seed(888)
  folds <- vfold_cv(train_data, v = 5, strata = cut_status)
  tune_res <- tune_grid(
    tune_wf, resamples = folds, grid = 10,
    metrics = metric_set(accuracy, roc_auc)
  )
  best_tree <- tune_res %>% select_best(metric = "roc_auc")
  final_fit <- tune_wf %>% finalize_workflow(best_tree) %>%
    fit(data = train_data)

  # Cache so subsequent launches do not need internet or retraining.
  saveRDS(final_fit, "final_fit.rds")
  saveRDS(pga_master, "pga_master.rds")
  saveRDS(course_data, "course_data.rds")
  message("Saved model and data cache for future launches.")
}

player_columns <- c("player", "start_date", "tournament_name", "course_name",
                    "sg_ott", "sg_app", "sg_arg", "sg_putt")
course_columns <- c("course", "adj_driving_distance")
if (!all(player_columns %in% names(pga_master))) {
  stop("Missing golfer columns: ",
       paste(setdiff(player_columns, names(pga_master)), collapse = ", "))
}
if (!all(course_columns %in% names(course_data))) {
  stop("Missing course columns: ",
       paste(setdiff(course_columns, names(course_data)), collapse = ", "))
}

pga_master <- pga_master %>% mutate(start_date = as.Date(start_date))
course_data <- course_data %>%
  mutate(adj_driving_distance = as.numeric(adj_driving_distance))

players <- sort(unique(na.omit(pga_master$player)))
default_player <- if ("Jordan Spieth" %in% players) "Jordan Spieth" else players[1]

# Associate events with their course, using exactly the course names in the
# model's course table. "The Masters" is a display label, not a model input.
events <- pga_master %>%
  filter(!is.na(tournament_name), !is.na(course_name)) %>%
  distinct(tournament_name, course_name) %>%
  filter(course_name %in% course_data$course) %>%
  mutate(event_label = if_else(
    tournament_name == "Masters Tournament", "The Masters", tournament_name
  )) %>%
  group_by(event_label) %>%
  slice(1) %>%
  ungroup() %>%
  arrange(event_label)
if (nrow(events) == 0) {
  stop("No tournaments in pga_master match courses in course_data.")
}
event_choices <- stats::setNames(as.character(seq_len(nrow(events))), events$event_label)
masters_row <- which(events$event_label == "The Masters")
default_event <- if (length(masters_row)) as.character(masters_row[1]) else "1"

features <- c("prior_sg_ott", "prior_sg_app", "prior_sg_arg",
              "prior_sg_putt", "adj_driving_distance")
feature_labels <- c("SG: Off the Tee", "SG: Approach", "SG: Around the Green",
                    "SG: Putting", "Adjusted Driving Distance (yd)")

# ---- Independent five-feature sensitivity comparison ----
# A single decision tree returns identical probabilities for any two inputs
# that land in the same leaf. This SECONDARY full-feature logistic regression
# produces continuous predictions to help users understand sensitivity.
# It is NOT the original baseline logistic model and must be labeled separately.
# Both models use only historical prior-event SG and course driving distance.
if (!all(paste0("prior_", c("sg_ott", "sg_app", "sg_arg", "sg_putt")) %in%
         names(pga_master))) {
  pga_master <- pga_master %>%
    arrange(player, start_date, tournament_name) %>%
    group_by(player) %>%
    mutate(prior_sg_ott = prior_avg(sg_ott),
           prior_sg_app = prior_avg(sg_app),
           prior_sg_arg = prior_avg(sg_arg),
           prior_sg_putt = prior_avg(sg_putt)) %>%
    ungroup()
}
if (!"cut_status" %in% names(pga_master)) {
  pga_master <- pga_master %>%
    mutate(cut_status = case_when(
      finish_pos == "CUT" ~ "Missed Cut",
      finish_pos %in% c("W/D", "WD", "DQ", "MDF") | is.na(finish_pos) ~ NA_character_,
      TRUE ~ "Made Cut"))
}

sensitivity_data <- pga_master %>%
  inner_join(course_data, by = c("course_name" = "course")) %>%
  select(start_date, cut_status, all_of(features)) %>%
  tidyr::drop_na() %>%
  mutate(cut_status = factor(cut_status, levels = c("Made Cut", "Missed Cut")))

sensitivity_fit <- NULL
if (nrow(sensitivity_data) >= 30 && n_distinct(sensitivity_data$cut_status) == 2) {
  date_levels <- sort(unique(sensitivity_data$start_date))
  sensitivity_cutoff <- date_levels[max(1, floor(0.80 * length(date_levels)))]
  sensitivity_train <- sensitivity_data %>%
    filter(start_date <= sensitivity_cutoff)
  if (n_distinct(sensitivity_train$cut_status) == 2) {
    sensitivity_fit <- tryCatch(
      glm(cut_status ~ prior_sg_ott + prior_sg_app + prior_sg_arg +
            prior_sg_putt + adj_driving_distance,
          data = sensitivity_train, family = binomial()),
      error = function(e) {warning("Sensitivity comparison unavailable: ", conditionMessage(e)); NULL}
    )
  }
}

# Diagnose whether the original decision tree actually varies across the
# historical inputs. This helps separate a UI issue from a one-leaf tree.
tree_unique_probabilities <- NA_integer_
if (nrow(sensitivity_data) > 0) {
  tree_unique_probabilities <- tryCatch({
    check_x <- sensitivity_data %>% select(all_of(features)) %>%
      distinct() %>% slice_head(n = 500)
    check_p <- predict(final_fit, new_data = check_x, type = "prob")
    length(unique(round(check_p[[".pred_Made Cut"]], 6)))
  }, error = function(e) NA_integer_)
}
message("Original decision tree: ", tree_unique_probabilities,
        " distinct probability values among up to 500 historic input rows.")
message("Five-feature logistic sensitivity comparison available: ", !is.null(sensitivity_fit))

# Exactly the historical feature definition used in the class notebook:
# the latest 5 event records; at least 3 nonmissing values in each SG category.
# Get the exact five historical records used to calculate each player's inputs.
get_recent_events <- function(golfer) {
  pga_master %>%
    filter(player == golfer, !is.na(start_date), start_date < Sys.Date()) %>%
    arrange(desc(start_date), tournament_name) %>%
    slice_head(n = 5)
}

get_recent_stats <- function(golfer) {
  history <- pga_master %>%
    filter(player == golfer, !is.na(start_date), start_date < Sys.Date()) %>%
    arrange(desc(start_date), tournament_name) %>%
    slice_head(n = 5)
  if (nrow(history) == 0) return(NULL)

  categories <- c("sg_ott", "sg_app", "sg_arg", "sg_putt")
  averages <- vapply(categories, function(nm) {
    v <- suppressWarnings(as.numeric(history[[nm]]))
    if (sum(!is.na(v)) < 3) return(NA_real_)
    mean(v, na.rm = TRUE)
  }, numeric(1))

  data.frame(
    prior_sg_ott  = unname(averages["sg_ott"]),
    prior_sg_app  = unname(averages["sg_app"]),
    prior_sg_arg  = unname(averages["sg_arg"]),
    prior_sg_putt = unname(averages["sg_putt"])
  )
}

make_prediction_input <- function(golfer, event_id) {
  event_id <- suppressWarnings(as.integer(event_id))
  if (is.na(event_id) || event_id < 1 || event_id > nrow(events)) return(NULL)
  event <- events[event_id, , drop = FALSE]
  stats <- get_recent_stats(golfer)
  if (is.null(stats)) return(NULL)

  distance <- course_data %>%
    filter(course == event$course_name[1]) %>%
    pull(adj_driving_distance)
  if (length(distance) == 0) return(NULL)

  stats$adj_driving_distance <- distance[1]
  list(
    x = stats[, features, drop = FALSE],
    player = golfer,
    event = event$event_label[1],
    course = event$course_name[1],
    event_id = as.character(event_id),
    history = get_recent_events(golfer)
  )
}

predict_cut <- function(x) {
  # These column names include spaces because the factor labels in the
  # original model are "Made Cut" and "Missed Cut".
  p <- predict(final_fit, new_data = x, type = "prob")
  cls <- predict(final_fit, new_data = x, type = "class")
  required <- c(".pred_Made Cut", ".pred_Missed Cut")
  if (!all(required %in% names(p))) {
    stop("The saved model's outcome must have levels 'Made Cut' and 'Missed Cut'.")
  }
  continuous_made <- NA_real_
  if (!is.null(sensitivity_fit)) {
    continuous_missed <- tryCatch(
      as.numeric(stats::predict(sensitivity_fit, newdata = x, type = "response"))[1],
      error = function(e) NA_real_
    )
    if (is.finite(continuous_missed)) continuous_made <- 1 - continuous_missed
  }
  list(
    made = as.numeric(p[[".pred_Made Cut"]][1]),
    missed = as.numeric(p[[".pred_Missed Cut"]][1]),
    class = as.character(cls$.pred_class[1]),
    continuous_made = continuous_made
  )
}

format_feature <- function(x, i) {
  if (i == 5) sprintf("%.1f", x) else sprintf("%.3f", x)
}

# ----- Consistent visual components -----
css <- '
body {background:#f2f4f7;color:#142b45;font-family:Georgia,"Times New Roman",serif;}
.container-fluid {max-width:1190px;padding:0 14px 35px;}
.banner {width:100%;height:auto;display:block;margin-top:12px;}
.nav-area {background:#fff;display:flex;justify-content:center;gap:5px;padding:9px 10px;}
.nav-area .btn {width:23%;background:#dce7f2;color:#0a345f;border:0;border-radius:4px;
  font:700 14px Arial,sans-serif;padding:11px 6px;}
.nav-area .btn:hover {background:#bad2e6;}
.nav-area .btn.active {background:#073b70;color:#fff;}
.screen {background:#fff;padding:23px 23px 28px;min-height:510px;border:1px solid #ced8e3;}
.section-heading {background:#073b70;color:#fff;text-align:center;font-size:25px;
  font-weight:700;padding:13px 15px;margin-bottom:12px;}
.subheading {font-style:italic;text-align:center;margin:12px 0 22px;}
.boxed {border:1px solid #c3d1df;background:#fff;margin-bottom:17px;}
.box-title {background:#073b70;color:#fff;padding:11px 13px;font-size:21px;font-weight:700;}
.box-body {padding:19px;}
.label-top {font:bold 16px Arial,sans-serif;color:#12365a;}
.control-label {font:bold 16px Arial,sans-serif;}
.form-control {border:1px solid #8199b0;border-radius:2px;}
.btn.go {background:#073b70;color:#fff;font:bold 18px Georgia,serif;border:0;
  border-radius:5px;padding:12px 25px;min-width:160px;}
.btn.go:hover {background:#0c568d;}
.btn.reset {background:#f4f7fc;color:#0d3e6c;font:bold 15px Arial,sans-serif;
  border:1px solid #68839e;padding:10px 18px;}
.btn.reset:hover {background:#e0ecfa;}
.info {background:#eef4f9;padding:13px 15px;border:1px solid #cfdae5;margin-top:15px;}
.small-note {color:#5f7081;font:12px Arial,sans-serif;margin-top:12px;}
.player-strip {display:flex;gap:24px;align-items:center;justify-content:center;margin-bottom:15px;}
.player-photo {width:150px;height:116px;object-fit:contain;border:1px solid #dae2e9;background:#f6f8fa;}
.player-placeholder {height:116px;width:150px;text-align:center;padding-top:26px;
  font-size:45px;background:#eff3f8;color:#3a5c7d;}
.result-status {padding:13px;text-align:center;font:700 24px Arial,sans-serif;
  border-radius:5px;margin-bottom:12px;}
.status-made {background:#d7f2d9;color:#115e2d;}
.status-missed {background:#fae2dd;color:#8a342c;}
.result-stats {display:flex;gap:10px;margin-bottom:12px;}
.stat {flex:1;padding:12px 7px;text-align:center;border-radius:5px;background:#e6ebf3;
  font:13px Arial,sans-serif;}
.stat.made {background:#dcf4e1;}
.stat strong {display:block;font:800 29px Arial,sans-serif;margin-bottom:3px;}
.progress-track {height:24px;border-radius:5px;background:#b4b8bf;display:flex;overflow:hidden;}
.progress-made {background:#138747;height:100%;}
.progress-missed {background:#abb1ba;height:100%;}
.factor {padding:13px 14px;border:1px solid #d1dce5;margin-bottom:10px;}
.factor strong {display:block;color:#0a3d69;font-size:16px;}
.factor small {font-style:italic;color:#657789;}
.history-table {width:100%;border-collapse:collapse;font:12px Arial,sans-serif;margin-top:10px;}
.history-table th,.history-table td {padding:7px 6px;border-bottom:1px solid #d9e2eb;text-align:left;}
.history-table th {background:#e3edf7;white-space:nowrap;}
.model-warning {background:#fff4d9;border:1px solid #dfbf64;color:#604a13;padding:12px;margin-top:12px;}
.input-grid {display:grid;grid-template-columns:minmax(150px,1fr) 92px 128px;
  gap:10px;align-items:center;border-bottom:1px solid #c9d5df;padding:8px 9px;}
.input-grid.header {background:#dce8f5;font-weight:700;}
.input-grid .form-group {margin-bottom:0;}
.input-grid .form-control {width:100%;}
.adjust-actions {display:flex;gap:14px;margin:17px 0 0;flex-wrap:wrap;}
.compare .result-status {font-size:21px;}
.compare .stat strong {font-size:24px;}
.compare .stat {font-size:12px;}
.sensitivity {margin-top:12px;border:1px dashed #81a3c3;background:#f3f8fc;
  border-radius:4px;padding:12px 14px;font-family:Arial,sans-serif;}
.sensitivity strong {color:#123c69;font-size:13px;}
.sensitivity-num {font-size:23px;color:#0a4a85;font-weight:800;margin:6px 0 0;}
@media (max-width: 760px) {
 .screen{padding:14px 10px;}.nav-area .btn{font-size:11px;}
 .player-strip{gap:9px;}.player-photo{width:90px;height:90px;}
 .input-grid{grid-template-columns:minmax(95px,1fr) 68px 90px;gap:4px;font-size:12px;}
 .result-stats{flex-wrap:wrap;}
}
'

nav_button <- function(id, label, icon_name, is_active) {
  actionButton(id, label, icon = icon(icon_name),
               class = paste("nav-button", if (is_active) "active" else ""))
}

sensitivity_display <- function(p) {
  if (is.null(p) || !is.finite(p$continuous_made)) return(NULL)
  div(class = "sensitivity",
      strong("Sensitivity check: five-feature logistic regression"),
      div(class = "sensitivity-num",
          sprintf("%.2f%% make the cut", 100 * p$continuous_made)),
      p(class = "small-note",
        "Separate comparison model trained on the same five inputs. It is NOT the",
        " tuned decision tree or the two-feature baseline from the report."))
}

prediction_display <- function(p) {
  made <- round(100 * p$made, 1)
  missed <- round(100 * p$missed, 1)
  div(
    div(class = paste("result-status", if (p$class == "Made Cut")
                      "status-made" else "status-missed"),
        if (p$class == "Made Cut") "MADE CUT" else "MISSED CUT"),
    div(class = "result-stats",
        div(class = "stat made", strong(sprintf("%.1f%%", made)), "Probability of Making Cut"),
        div(class = "stat", strong(sprintf("%.1f%%", missed)), "Probability of Missing Cut")),
    div(class = "progress-track",
        div(class = "progress-made", style = sprintf("width:%.3f%%", 100 * p$made)),
        div(class = "progress-missed", style = sprintf("width:%.3f%%", 100 * p$missed))),
    div(class = "small-note", "Tuned decision tree. This output is constant within each terminal leaf; probabilities are not calibrated.")
  )
}

historical_details <- function(history) {
  if (is.null(history) || nrow(history) == 0) return(NULL)
  history <- history %>%
    transmute(
      `Tournament` = tournament_name,
      `Date` = as.character(start_date),
      `Off Tee` = sg_ott,
      `Approach` = sg_app,
      `Around Green` = sg_arg,
      `Putting` = sg_putt
    )
  tags$details(
    style = "margin-top:13px;border:1px solid #d1dce5;padding:12px;",
    tags$summary(style = "font-weight:bold;cursor:pointer;",
                 "Inspect the five historical tournaments used"),
    tags$p(class = "small-note",
           "These are the five most recent available 2025 event records; missing values are not replaced. At least three valid strokes-gained observations per category are required."),
    tags$div(style = "overflow-x:auto;",
             tags$table(class = "history-table",
                        tags$thead(tags$tr(lapply(names(history), tags$th))),
                        tags$tbody(lapply(seq_len(nrow(history)), function(i) {
                          tags$tr(lapply(seq_along(history), function(j) {
                            val <- history[[j]][i]
                            tags$td(if (is.na(val)) "—" else if (is.numeric(val)) sprintf("%.3f", val) else as.character(val))
                          }))
                        }))))
  )
}

choice_inputs <- function(selected_player, selected_event) {
  tagList(
    selectInput("golfer", "Golfer", choices = players,
                selected = selected_player, width = "100%"),
    selectInput("event_id", "Event", choices = event_choices,
                selected = selected_event, width = "100%")
  )
}

ui <- fluidPage(
  tags$head(tags$style(HTML(css))),
  tags$img(src = "banner.png", class = "banner",
           alt = "PGA Tour Cut Prediction — Sports Group 2"),
  uiOutput("navigation"),
  div(class = "screen", uiOutput("screen_content"))
)

server <- function(input, output, session) {
  page <- reactiveVal("select")
  original <- reactiveVal(NULL)
  original_prediction <- reactiveVal(NULL)
  updated_values <- reactiveVal(NULL)
  updated_prediction <- reactiveVal(NULL)
  last_selection <- reactiveVal(list(player = default_player, event_id = default_event))

  observeEvent(input$nav_predict, page("select"))
  observeEvent(input$nav_review, page("review"))
  observeEvent(input$nav_model, page("model"))
  observeEvent(input$nav_about, page("about"))
  observeEvent(input$back_to_selection, page("select"))
  observeEvent(input$go_review, page("review"))

  output$navigation <- renderUI({
    current <- page()
    div(class = "nav-area",
        nav_button("nav_predict", "Predict Cut", "bar-chart", current %in% c("select", "results")),
        nav_button("nav_review", "Human Review", "user", current == "review"),
        nav_button("nav_model", "Model Info", "database", current == "model"),
        nav_button("nav_about", "About", "info-circle", current == "about"))
  })

  observeEvent(input$run_prediction, {
    req(input$golfer, input$event_id)
    last_selection(list(player = input$golfer, event_id = input$event_id))
    record <- make_prediction_input(input$golfer, input$event_id)
    if (is.null(record) || any(!is.finite(unlist(record$x[1, , drop = FALSE], use.names = FALSE)))) {
      showNotification(
        "Not enough valid recent strokes-gained data for this golfer, or the course is missing its driving-distance value. Try another selection.",
        type = "error", duration = 9
      )
      return()
    }
    p <- tryCatch(predict_cut(record$x), error = function(e) {
      showNotification(paste("Model prediction failed:", conditionMessage(e)),
                       type = "error", duration = 12)
      NULL
    })
    if (is.null(p)) return()
    message(sprintf("PGA SELECTED: %s | %s | course distance %.1f | SG OTT %.3f APP %.3f ARG %.3f PUTT %.3f | tree made %.3f",
                    record$player, record$event, record$x$adj_driving_distance,
                    record$x$prior_sg_ott, record$x$prior_sg_app,
                    record$x$prior_sg_arg, record$x$prior_sg_putt, p$made))
    original(record)
    original_prediction(p)
    updated_values(NULL)
    updated_prediction(NULL)
    page("results")
  })

  observeEvent(input$update_prediction, {
    record <- original()
    req(record)
    next_x <- record$x
    for (nm in features) {
      new_value <- input[[paste0("edit_", nm)]]
      if (length(new_value) != 1 || is.null(new_value) || !is.finite(new_value)) {
        showNotification("Each adjusted value must be a valid number.",
                         type = "error")
        return()
      }
      next_x[[nm]] <- as.numeric(new_value)
    }
    p <- tryCatch(predict_cut(next_x), error = function(e) {
      showNotification(paste("Updated prediction failed:", conditionMessage(e)),
                       type = "error", duration = 12)
      NULL
    })
    if (is.null(p)) return()
    message(sprintf("PGA UPDATED: tree made %.3f | logistic made %.3f | input values: %s",
                    p$made, p$continuous_made,
                    paste(sprintf("%s=%.3f", features, unlist(next_x[1, features])), collapse=", ")))
    updated_values(next_x)
    updated_prediction(p)
  })

  observeEvent(input$reset_inputs, {
    record <- original()
    req(record)
    updated_values(NULL)
    updated_prediction(NULL)
    for (nm in features) {
      updateNumericInput(session, paste0("edit_", nm), value = record$x[[nm]][1])
    }
  })

  # Presenter demo: find a real input combination from the historical
  # model data that yields a different tuned-tree probability.
  observeEvent(input$try_contrasting, {
    record <- original()
    req(record)
    candidates <- sensitivity_data %>% select(all_of(features)) %>% distinct()
    if (nrow(candidates) == 0) {
      showNotification("No historical comparison examples available.", type="warning")
      return()
    }
    candidate_probs <- tryCatch(
      predict(final_fit, new_data=candidates, type="prob")[[".pred_Made Cut"]],
      error = function(e) NULL
    )
    if (is.null(candidate_probs)) {
      showNotification("Could not evaluate comparison scenarios.", type="error")
      return()
    }
    old_p <- original_prediction()$made
    alternatives <- which(is.finite(candidate_probs) &
                          abs(candidate_probs - old_p) > 0.00001)
    if (!length(alternatives)) {
      showNotification("The tuned tree gives the same value for every historical example tested. Check Model Info; the secondary logistic model can illustrate sensitivity.",
                       type="warning", duration=12)
      return()
    }
    scales <- vapply(features, function(nm) {
      value <- stats::sd(candidates[[nm]], na.rm=TRUE)
      if (!is.finite(value) || value <= 0) 1 else value
    }, numeric(1))
    distances <- vapply(alternatives, function(i) {
      deltas <- vapply(features, function(nm) {
        (as.numeric(candidates[[nm]][i]) - as.numeric(record$x[[nm]][1])) / scales[nm]
      }, numeric(1))
      sum(deltas^2)
    }, numeric(1))
    scenario <- candidates[alternatives[which.min(distances)], features, drop=FALSE]
    scenario_p <- predict_cut(scenario)
    updated_values(scenario)
    updated_prediction(scenario_p)
    for (nm in features) {
      updateNumericInput(session, paste0("edit_", nm), value=scenario[[nm]][1])
    }
    showNotification("Loaded a hypothetical historical scenario that produces a different tree prediction.",
                     type="message", duration=9)
  })

  output$screen_content <- renderUI({
    current <- page()
    selection <- last_selection()

    if (current == "select") {
      return(tagList(
        div(class = "section-heading", "Golfer and Tournament Selection"),
        div(class = "subheading", "Select a golfer and event. The app will recalculate historical inputs before running the model."),
        div(style = "max-width:880px;margin:auto;",
            div(class = "boxed",
                div(class = "box-body",
                    choice_inputs(selection$player, selection$event_id),
                    p(class = "small-note", "The event selector determines the course's adjusted driving distance. Tournament names are not direct model predictors."),
                    div(style = "text-align:center;margin-top:28px;",
                        actionButton("run_prediction", "Continue",
                                     icon = icon("play"), class = "go")),
                    p(class = "small-note",
                      "Historical demonstration using available 2025 performance data. ",
                      "Not a current forecast for the 2027 Masters."))))
      ))
    }

    if (current == "model") {
      return(tagList(
        div(class = "section-heading", "Model Info"),
        h3("How the prediction is calculated"),
        p("The app uses the tuned supervised decision tree from the group's ISyE 562 analysis. ",
          "It receives four prior-event strokes-gained averages and the course's ",
          "adjusted driving distance. It predicts whether a golfer will make or miss the cut."),
        div(class = "boxed", div(class = "box-title", "Five Inputs"),
            div(class = "box-body", tags$ul(lapply(feature_labels, tags$li)))),
        div(class = "boxed", div(class = "box-title", "Evaluation on the Held-Out 2025 Test Set"),
            div(class = "box-body",
                p(strong("Accuracy: 74.5%  |  ROC AUC: 0.697  |  Missed-cut recall: 13.8%")),
                p("These are the team's reported decision-tree metrics from its ",
                  "revised notebook. The model identified 8 of 58 missed cuts in the test set."),
                p("These results indicate limited ability to flag missed cuts; ",
                  "probability estimates have not been calibrated."),
                p(strong("Decision-tree variability check: "),
                  if (is.na(tree_unique_probabilities))
                    "Could not calculate." else
                    paste(tree_unique_probabilities,
                          "distinct probability estimates across a sample of historical inputs.")),
                if (!is.na(tree_unique_probabilities) && tree_unique_probabilities <= 1)
                  div(class = "model-warning",
                      "Important: the current cached tree is effectively returning a single probability across sampled cases. This is a model issue, not a Shiny input error."),
                p("A tree assigns the same probability to all inputs in the same leaf. ",
                  "The Human Review page also shows a separate full-feature logistic ",
                  "regression comparison, which can respond to smaller changes.")))
      ))
    }

    if (current == "about") {
      return(tagList(
        div(class = "section-heading", "About the Application"),
        h3("Purpose and Audience"),
        p("This prototype helps golf fans and analysts explore whether a PGA Tour golfer ",
          "is predicted to make the cut at a selected tournament. The result is intended ",
          "as a decision-support estimate, not a guarantee."),
        h3("Why human review matters"),
        p("Recent form, injuries, weather and other factors may not appear in the model's ",
          "historical data. Users can test alternative numerical assumptions without ",
          "changing the source data or retraining the decision tree."),
        p("To make the effects of small input changes easier to see, the app also provides ",
          "a separately labeled, five-variable logistic regression comparison. ",
          "This is a secondary sensitivity analysis and is not the group's original ",
          "two-variable baseline or advanced decision tree."),
        div(class = "info",
            strong("Important limitation: "),
            "The example uses available 2025 data and a model fitted on historical ",
            "tournaments. It is not a validated live forecast for future events."),
        p(class = "small-note", "Sports Group 2 | ISyE 562 | University project")
      ))
    }

    record <- original()
    p0 <- original_prediction()
    if (is.null(record) || is.null(p0)) {
      return(tagList(
        div(class = "section-heading", "Run a Prediction First"),
        p("Select a golfer and event on the Predict Cut tab, then click Continue."),
        actionButton("back_to_selection", "Go to Predict Cut", class = "go")
      ))
    }

    if (current == "results") {
      return(tagList(
        fluidRow(
          column(4,
            div(class = "boxed",
                div(class = "box-title", "Golfer and Tournament Selection"),
                div(class = "box-body",
                    choice_inputs(record$player, record$event_id),
                    p(class = "small-note", paste("Course:", record$course)),
                    actionButton("run_prediction", "Continue", class = "go")))),
          column(8,
            div(class = "boxed",
                div(class = "box-title", "Prediction Results"),
                div(class = "box-body",
                    div(class = "player-strip",
                        if (record$player == "Jordan Spieth")
                          tags$img(src = "spieth.png", class = "player-photo",
                                   alt = "Jordan Spieth portrait from the paper prototype")
                        else div(class = "player-placeholder", icon("user")),
                        div(style = "flex:1;", h3(record$player, style = "margin-top:0;"),
                            p(record$event), prediction_display(p0))),
                    h4("Factors Considered", style = "text-align:center;"),
                    div(class = "factor", strong("Historical strokes-gained performance"),
                        tags$small(sprintf("Prior SG: OTT %.3f | APP %.3f | ARG %.3f | PUTT %.3f",
                                      record$x$prior_sg_ott, record$x$prior_sg_app,
                                      record$x$prior_sg_arg, record$x$prior_sg_putt))),
                    div(class = "factor", strong("Course characteristic"),
                        tags$small(sprintf("Adjusted driving distance: %.1f yd",
                                      record$x$adj_driving_distance))),
                    div(class = "info",
                        strong("Selected golfer and event: "),
                        paste(record$player, "—", record$event),
                        p(class = "small-note",
                          "The five numbers above are recalculated for this selection. ",
                          "They are the exact inputs passed to the saved decision tree.")),
                    historical_details(record$history),
                    if (!is.na(tree_unique_probabilities) && tree_unique_probabilities <= 1)
                      div(class = "model-warning",
                          tags$b("Model limitation detected: "),
                          "The saved decision tree returned only one distinct probability across the sampled historical inputs. Selecting a different golfer may change the inputs without changing the output. The model should be reviewed or retrained for better discrimination."),
                    sensitivity_display(p0),
                    div(style = "text-align:center;margin-top:14px;",
                        actionButton("go_review", "Adjust Model", class = "go"))))))
      ))
    }

    # Page 3 from the paper prototype: human review and comparison.
    p1 <- updated_prediction()
    edited <- updated_values()
    tagList(
      fluidRow(
        column(6,
          div(class = "boxed",
              div(class = "box-title", "Model Inputs"),
              div(class = "box-body",
                  div(class = "input-grid header", "Variable", "Original", "Adjusted"),
                  lapply(seq_along(features), function(i) {
                    nm <- features[i]
                    old <- record$x[[nm]][1]
                    current_value <- if (is.null(edited)) old else edited[[nm]][1]
                    div(class = "input-grid",
                        span(feature_labels[i]),
                        span(format_feature(old, i)),
                        numericInput(paste0("edit_", nm), label = NULL,
                                     value = current_value,
                                     step = if (i == 5) 0.1 else 0.001,
                                     width = "100%"))
                  }),
                  div(class = "adjust-actions",
                      actionButton("reset_inputs", "Reset Inputs",
                                   icon = icon("refresh"), class = "reset"),
                      actionButton("update_prediction", "Update Prediction",
                                   icon = icon("play"), class = "go"),
                      actionButton("try_contrasting", "Try contrasting scenario",
                                   icon = icon("random"), class = "reset")),
                  p(class = "small-note", "The contrasting scenario uses other historical input values purely to illustrate the decision tree's thresholds; it is not a new forecast for the selected golfer."),
                  div(class = "info",
                      strong("Example: "),
                      "If an analyst believes recent putting has improved, try changing ",
                      "the Prior SG: Putting value from -0.270 to 0.200. ",
                      "The predicted probability may or may not change because ",
                      "decision trees update only when a split threshold is crossed. ",
                      "Try contrasting scenario uses a historical input combination ",
                      "to demonstrate a different tree probability, when available.")))),
        column(6,
          div(class = "boxed compare",
              div(class = "box-title", "Prediction Results"),
              div(class = "box-body",
                  h4("Original Prediction — tuned tree"), prediction_display(p0),
                  sensitivity_display(p0),
                  tags$hr(), h4("Updated Prediction — tuned tree"),
                  if (is.null(p1)) {
                    div(class = "info", "Adjust a value and click Update Prediction to compare outcomes.")
                  } else {
                    tagList(
                      prediction_display(p1),
                      sensitivity_display(p1),
                      div(class = "info",
                        strong("Scenario status: "),
                        if (is.null(edited)) "No adjusted inputs stored." else {
                          changed <- features[vapply(features, function(nm) {
                            !isTRUE(all.equal(as.numeric(edited[[nm]][1]),
                                              as.numeric(record$x[[nm]][1])))
                          }, logical(1))]
                          if (length(changed) == 0) "No input values changed." else
                            paste("Changed", length(changed), "input(s):",
                                  paste(feature_labels[match(changed, features)], collapse = ", "))
                        },
                        p(class = "small-note",
                          if (abs(p1$made - p0$made) < 1e-7)
                            "The tuned tree probability is unchanged: these inputs reached the same leaf. This is expected tree behavior, not an app error. The separate logistic comparison can show smaller changes."
                          else
                            sprintf("The tuned tree changed by %+.1f percentage points because the adjusted values crossed one or more split thresholds.",
                                    100 * (p1$made - p0$made)))
                      )
                    )
                  })),
          div(class = "boxed",
              div(class = "box-title", "Why Might a User Adjust the Inputs?"),
              div(class = "box-body",
                  tags$ul(
                    tags$li("Recent performance not captured by historical averages"),
                    tags$li("Injuries, swing changes, or recovery"),
                    tags$li("Course conditions or other expert information")),
                  p(class = "small-note",
                    "Adjustments are hypothetical scenarios. They do not edit ",
                    "historical data or retrain the model."))))
      )
    )
  })
}

shinyApp(ui = ui, server = server)
